"""Check a saved open-gripper approach against the live RoboDojo scene."""

import argparse
import json
import os
from pathlib import Path

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from align_table import run_bottle_episode


STAGES = ("pregrasp", "grasp")


def candidates_from_report(report, try_next, skip_ranks=()):
    rank = report["selected_candidate_rank"]
    complete = [attempt for attempt in report["attempts"]
                if all(attempt[stage]["status"] == "success" for stage in STAGES)]
    selected = next((attempt for attempt in complete if attempt["rank"] == rank), None)
    if report["start_state_blocked"] or selected is None:
        raise ValueError("规划报告中没有可复核的两段轨迹")
    remaining = sorted((attempt for attempt in complete if attempt is not selected),
                       key=lambda attempt: attempt["score"], reverse=True)
    ordered = [attempt for attempt in (selected, *remaining) if attempt["rank"] not in skip_ranks]
    if not ordered:
        raise ValueError("排除指定编号后没有可复核的轨迹")
    return ordered if try_next else ordered[:1]


def load_positions(attempt, initial_joints):
    parts = {stage: np.asarray(attempt[stage]["position"], dtype=float) for stage in STAGES}
    for stage, positions in parts.items():
        if (positions.ndim != 2 or positions.shape[0] == 0 or positions.shape[1:] != initial_joints.shape
                or not np.isfinite(positions).all()):
            raise ValueError(f"候选 {attempt['rank']} 的 {stage} 关节轨迹数据无效")
    if not np.allclose(parts["pregrasp"][0], initial_joints, rtol=0, atol=1e-3):
        raise ValueError(f"候选 {attempt['rank']} 的起点与仿真不一致")
    if not np.allclose(parts["pregrasp"][-1], parts["grasp"][0], rtol=0, atol=1e-3):
        raise ValueError(f"候选 {attempt['rank']} 的两段轨迹接不上")
    return parts


def under(path, root):
    return path == root or path.startswith(root + "/")


def collect_hits(query, *args):
    hits = set()

    def record(hit):
        hits.add((str(hit.collision), str(hit.rigid_body)))
        return True

    query(*args, record, False)
    return hits


def hull_boxes(vertices, slices=8):
    """Conservatively cover a convex collision hull with boxes along its longest axis."""
    low, high = vertices.min(axis=0), vertices.max(axis=0)
    whole_box = ((low + high) / 2, np.maximum((high - low) / 2, 1e-5))
    try:
        hull = ConvexHull(vertices)
    except QhullError:
        return [whole_box]
    axis = int(np.argmax(high - low))
    limits = np.linspace(low[axis], high[axis], slices + 1)
    edges = np.concatenate((hull.simplices[:, :2], hull.simplices[:, 1:], hull.simplices[:, [0, 2]]))
    edges = np.unique(np.sort(edges, axis=1), axis=0)
    start, end = vertices[edges[:, 0]], vertices[edges[:, 1]]
    delta = end - start
    edge_min, edge_max = np.minimum(start[:, axis], end[:, axis]), np.maximum(start[:, axis], end[:, axis])

    # Clipping by a pair of planes creates new vertices at intersections with
    # hull edges. Including them keeps each box enclosing the entire slice.
    sections = []
    for level in limits:
        intersects = (edge_min < level) & (level < edge_max)
        ratios = (level - start[intersects, axis]) / delta[intersects, axis]
        sections.append(start[intersects] + delta[intersects] * ratios[:, None])

    boxes = []
    for index, (left, right) in enumerate(zip(limits[:-1], limits[1:], strict=True)):
        inside = (vertices[:, axis] >= left) & (vertices[:, axis] <= right)
        points = np.concatenate((vertices[inside], sections[index], sections[index + 1]))
        if len(points) == 0:
            return [whole_box]
        lo, hi = points.min(axis=0), points.max(axis=0)
        boxes.append(((lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-5)))
    return boxes


def finger_box(stage, path, *, refine=False):
    """Cover the actual collision hull in the link frame, including empty corners only in the broad phase."""
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.XformCache()
    finger = stage.GetPrimAtPath(path)
    if not finger.IsValid():
        raise ValueError(f"找不到夹指 {path}")
    finger_from_world = np.linalg.inv(np.asarray(cache.GetLocalToWorldTransform(finger)).T)
    vertices = []
    for prim in Usd.PrimRange(finger, Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        owner = prim
        while owner != finger and not owner.HasAPI(UsdPhysics.CollisionAPI):
            owner = owner.GetParent()
        if not owner.HasAPI(UsdPhysics.CollisionAPI) or not UsdPhysics.CollisionAPI(owner).GetCollisionEnabledAttr().Get():
            continue
        points = np.asarray(UsdGeom.Mesh(prim).GetPointsAttr().Get(), dtype=float)
        finger_from_mesh = finger_from_world @ np.asarray(cache.GetLocalToWorldTransform(prim)).T
        vertices.append(points @ finger_from_mesh[:3, :3].T + finger_from_mesh[:3, 3])
    if not vertices:
        raise ValueError(f"找不到夹指的碰撞网格 {path}")
    points = np.concatenate(vertices)
    low, high = points.min(axis=0), points.max(axis=0)
    if not np.isfinite(points).all() or np.any(high <= low):
        raise ValueError(f"夹指碰撞网格尺寸无效 {path}")
    center, half = (low + high) / 2, (high - low) / 2
    if refine:
        # 86 mm X5 fingers taper at the tip. Slice the convex hull, not
        # just the point samples: every cross-section stays covered.
        return center, half, hull_boxes(points, slices=16)
    return center, half


def verify_scene_queries(task_env, query, table, other_arm_root):
    import carb

    roots = {"table": str(table.prim_path), "other_arm": other_arm_root}
    layout = task_env.scene_manager.layout_manager
    for label in ("bottle0", "bottle1", "bottle2", "bottle3", "dustbin", "camera_stand"):
        name = layout.get_instance_name(0, label)
        obj = layout.get_scene_object(0, name) if name else None
        root = getattr(obj, "usd_prim_path", None)
        if not root:
            raise ValueError(f"仿真中找不到 {label} 的碰撞体路径")
        roots[label] = str(root)

    center, _ = table.get_world_pose()
    # One positive control checks all expected shapes, including the hollow bin.
    hits = collect_hits(query.overlap_sphere, 2.0, carb.Float3(*map(float, center)))
    missing = [label for label, root in roots.items()
               if not any(under(path, root) for pair in hits for path in pair)]
    if missing:
        raise ValueError(f"PhysX 对照查询未命中: {', '.join(missing)}。无法判定轨迹可通过")
    return roots


def path_geometry(planner, arm, positions, world_from_base):
    from curobo.types import JointState
    from utils.transformer import pose_to_matrix

    motion = planner.motion_planner
    full = np.stack([planner._build_cspace_joint_values(row) for row in positions])
    state = motion.compute_kinematics(JointState.from_position(
        planner.device_cfg.to_device(full).unsqueeze(0), joint_names=planner.cspace_joint_names,
    ))
    spheres = state.robot_spheres[0].detach().cpu().numpy().astype(float)
    spheres[..., :3] = spheres[..., :3] @ world_from_base[:3, :3].T + world_from_base[:3, 3]
    tool = state.tool_poses.get_link_pose(arm.ee_link_name).get_pose_vector().detach().cpu().numpy()
    if len(spheres) != len(positions) or tool.shape != (len(positions), 7):
        raise ValueError("正向运动学未返回全部轨迹点")
    radii = spheres[..., 3]
    if (not np.isfinite(tool).all() or not np.isfinite(radii).all()
            or not np.isfinite(spheres[radii > 0]).all()):
        raise ValueError("正向运动学返回无效的位姿或碰撞球")
    world_from_tool = world_from_base @ np.stack([pose_to_matrix(p) for p in tool])
    config = motion.kinematics.config.kinematics_config
    names = {index: name for name, index in config.link_name_to_idx_map.items()}
    indices = config.link_sphere_idx_map.detach().cpu().tolist()
    if len(indices) != spheres.shape[1]:
        raise ValueError("碰撞球与连杆的索引数量不一致")
    links = [names.get(index) for index in indices]
    if any(link is None and np.any(radii[:, index] > 0) for index, link in enumerate(links)):
        raise ValueError("存在无法定位到连杆的有效碰撞球")
    return spheres, world_from_tool, links


def first_overlap(query, spheres, sphere_links, tool_poses, fingers, roots, arm_root, base_link,
                  allowed_pairs=()):
    import carb

    def blocked(link, sphere, hits):
        found = []
        for collision, body in sorted(hits):
            if under(collision, arm_root) or under(body, arm_root):
                continue
            obstacle = next((label for label, root in roots.items()
                             if under(collision, root) or under(body, root)), "other_scene_collider")
            if (link, obstacle) not in allowed_pairs:
                found.append({"link": link, "sphere_index": sphere, "obstacle": obstacle,
                              "collision_path": collision, "rigid_body_path": body})
        return found

    def check_box(link, pose, rotation, center, half):
        world_center = pose[:3, :3] @ center + pose[:3, 3]
        hits = collect_hits(query.overlap_box, carb.Float3(*half), carb.Float3(*world_center), rotation)
        return blocked(link, None, hits)

    for waypoint, (row, world_from_tool) in enumerate(zip(spheres, tool_poses, strict=True)):
        found = []
        for sphere, (x, y, z, radius) in enumerate(row):
            link = sphere_links[sphere]
            if radius <= 0 or link == base_link:
                continue
            hits = collect_hits(query.overlap_sphere, radius, carb.Float3(x, y, z))
            found.extend(blocked(link, sphere, hits))
        for link, (tool_from_finger, center, half, *detail) in fingers.items():
            pose = world_from_tool @ tool_from_finger
            rotation = carb.Float4(*Rotation.from_matrix(pose[:3, :3]).as_quat())
            contacts = check_box(link, pose, rotation, center, half)
            if contacts and detail and detail[0]:
                for sub_center, sub_half in detail[0]:
                    contacts = check_box(link, pose, rotation, sub_center, sub_half)
                    if contacts:
                        break
            found.extend(contacts)
        if found:
            return {"checked_waypoints": waypoint + 1, "first_overlap_index": waypoint, "hits": found}
    return {"checked_waypoints": len(spheres), "first_overlap_index": None, "hits": []}


def audit(task_env, plan, try_next, skip_ranks):
    from omni.physx import get_physx_scene_query_interface
    from utils.transformer import pose_to_matrix

    layout_id = int(task_env.current_env_seed_map[0])
    manager = task_env.robot_manager
    arm = manager.get_robot_by_arm_name(plan["arm"])
    planner = manager.planner[arm.robot_name]
    if layout_id != plan["layout_id"] or list(arm.arm_joints_name) != plan["joint_names"]:
        raise ValueError("布局或关节顺序与规划报告不一致")
    q0 = manager.get_joint(arm, env_idx_list=[0])[0]
    gripper_joints = manager.get_end_effector_real_val(arm, env_idx_list=[0])[0]
    if not np.allclose(gripper_joints, arm.gripper_scale[1], rtol=0, atol=2e-3):
        raise ValueError(f"夹爪未处于预期的张开位置: {gripper_joints.tolist()}")
    world_from_base = pose_to_matrix(manager.get_link_pose(arm, arm.base_link, env_idx_list=[0])[0])
    alignment = plan["table_alignment"]
    table = task_env.scene_manager._tables[0]
    table_pose = np.concatenate(table.get_world_pose())
    if (not np.allclose(world_from_base, pose_to_matrix(alignment["arm_base_pose_world"]), rtol=0, atol=1e-4)
            or not np.allclose(pose_to_matrix(table_pose), pose_to_matrix(alignment["table_pose_world"]), rtol=0, atol=1e-4)
            or not np.allclose(table.get_local_scale(), alignment["table_dims_m"], rtol=0, atol=1e-4)):
        raise ValueError("机械臂底座或桌板与规划报告不一致")

    env_root = task_env.sim.scene.env_prim_paths[0]
    index = manager.robot_list.index(arm)
    arm_root = f"{env_root}/robot{index}"
    other_arm_root = f"{env_root}/robot{1 - index}"
    query = get_physx_scene_query_interface()
    roots = verify_scene_queries(task_env, query, table, other_arm_root)
    print(f"[scene] PhysX 对照命中 {len(roots)} 个场景对象", flush=True)

    live_tool = pose_to_matrix(manager.get_link_pose(arm, arm.ee_link_name, env_idx_list=[0])[0])
    fingers = {}
    for link in arm.gripper_finger_links:
        current = pose_to_matrix(manager.get_link_pose(arm, link, env_idx_list=[0])[0])
        center, half = finger_box(task_env.sim.scene.stage, f"{arm_root}/{link}")
        fingers[link] = (np.linalg.solve(live_tool, current), center, half)

    results = []
    selected = None
    for attempt in candidates_from_report(plan, try_next, skip_ranks):
        rank = attempt["rank"]
        result = {"rank": rank, "segments": {}}
        results.append(result)
        for stage, positions in load_positions(attempt, q0).items():
            spheres, tool, links = path_geometry(planner, arm, positions, world_from_base)
            if stage == "pregrasp" and not np.allclose(tool[0], live_tool, rtol=0, atol=2e-3):
                raise ValueError("cuRobo 末端起点位姿与仿真读数不一致")
            findings = first_overlap(query, spheres, links, tool, fingers, roots, arm_root, arm.base_link)
            result["segments"][stage] = {"total_waypoints": len(positions), **findings}
            if findings["hits"]:
                hit = findings["hits"][0]
                print(f"[scene] 候选 {rank} {stage} 第 {findings['first_overlap_index'] + 1} 个轨迹点重叠"
                      f" {hit['link']} → {hit['obstacle']}", flush=True)
                break
            print(f"[scene] 候选 {rank} {stage} 已检查 {len(positions)} 个轨迹点", flush=True)
        else:
            selected = rank
            break
    return {"layout_id": layout_id, "arm": plan["arm"], "open_gripper_joint_positions_m": gripper_joints.tolist(),
            "skipped_ranks": skip_ranks,
            "query_control_paths": roots, "scope": "moving_arm_spheres_and_open_finger_boxes_at_saved_waypoints",
            "clear_candidate_rank": selected, "attempts": results}


def eval_one_episode(TASK_ENV, model_client):
    source = Path(os.environ["ROBODOJO_CLEARANCE_INPUT"])
    output = Path(os.environ["ROBODOJO_P0_REPORT"])
    try:
        report = audit(TASK_ENV, json.loads(source.read_text(encoding="utf-8")),
                       os.environ["ROBODOJO_CLEARANCE_TRY_NEXT"] == "1",
                       json.loads(os.environ["ROBODOJO_CLEARANCE_SKIP_RANKS"]))
    except (KeyError, ValueError, RuntimeError) as exc:
        report = {"error": str(exc)}
    report["motion_report"] = str(source)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[scene] 复核报告 {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--motion-report", required=True, type=Path)
    parser.add_argument("--try-next", action="store_true", help="首选遇阻后按分数继续检查其他轨迹")
    parser.add_argument("--skip-ranks", nargs="+", type=int, default=[], help="跳过已有其他碰撞证据的候选编号")
    args = parser.parse_args()
    source = args.motion_report.resolve()
    try:
        candidates_from_report(json.loads(source.read_text(encoding="utf-8")), args.try_next, args.skip_ranks)
        output = run_bottle_episode(
            __file__, run_prefix="robodojo_scene_", report_name="scene_clearance.json", enable_scene_queries=True,
            variables={"ROBODOJO_CLEARANCE_INPUT": str(source),
                       "ROBODOJO_CLEARANCE_TRY_NEXT": str(int(args.try_next)),
                       "ROBODOJO_CLEARANCE_SKIP_RANKS": json.dumps(args.skip_ranks)},
        )
    except (OSError, KeyError, ValueError) as exc:
        parser.exit(1, f"[scene] {exc}\n")
    report = json.loads(output.read_text(encoding="utf-8"))
    if "error" in report:
        parser.exit(1, f"[scene] 复核未完成 {report['error']}。报告 {output}\n")
    rank = report["clear_candidate_rank"]
    if rank is None:
        parser.exit(1, f"[scene] 已检查的候选均存在重叠。报告 {output}\n")
    print(f"[scene] PASS: 候选 {rank} 的两段轨迹在检查点均未发现重叠。报告 {output}", flush=True)


if __name__ == "__main__":
    main()
