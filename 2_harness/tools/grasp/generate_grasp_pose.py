"""Generate and rank GraspGenX candidates for one measured object."""

import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from align_table import align_table
from check_motion import load_candidates
from check_scene_clearance import collect_hits, under
from verify_sim_lift import bottle_pose
from tools.perception.measure_object import save_cloud

from .pose_ik import endpoint_ik_mask
from .reach import candidate_arm_options, read_arm_geometry
from .scene_screen import screen_grasps


def _view_hits(ctx, points, rgbd_path):
    """Cast each ray from the optical center that actually recorded the point."""
    import carb

    query = ctx.scene_query
    with np.load(rgbd_path, allow_pickle=False) as observations:
        origin = np.linalg.inv(observations["world_to_camera_optical"])[:3, 3]
    if points.ndim != 2 or points.shape[1] != 3 or len(points) < 12 or not np.isfinite(points).all():
        raise ValueError("目标点云有效点不足")

    target_root = ctx.roots["target"]
    hits = 0
    for point in points[np.linspace(0, len(points) - 1, 25, dtype=int)]:
        direction = point - origin
        distance = float(np.linalg.norm(direction))
        if distance <= 0:
            continue
        hit = query.raycast_closest(carb.Float3(*origin), carb.Float3(*(direction / distance)), distance + 0.020)
        if (hit.get("hit") and abs(float(hit["distance"]) - distance) <= 0.020
                and (under(hit["collision"], target_root) or under(hit["rigidBody"], target_root))):
            hits += 1
    return hits


def verify_observation_target(ctx, object_id, cloud_path):
    """Keep the local PhysX guard on each contributing view, before planning."""
    import carb

    center = ctx.task_env.scene_manager._tables[0].get_world_pose()[0]
    nearby = collect_hits(ctx.scene_query.overlap_sphere, 2.0, carb.Float3(*map(float, center)))
    if any(not any(under(path, root) for pair in nearby for path in pair) for root in ctx.roots.values()):
        raise ValueError("PhysX 对照查询未命中桌面或目标")

    detection = ctx.detections[object_id]
    sources = detection["sources"]
    valid = {}
    for camera, source in sources.items():
        hits = _view_hits(ctx, source["cloud"][0], source["rgbd"])
        if hits >= 12:
            valid[camera] = source
        ctx.log(f"目标复核 · {camera} 命中 {hits}/25 条射线" + ("，跳过此视角" if hits < 12 else ""))
    if not valid:
        raise ValueError("全部视角均未通过目标复核，请核对目标编号或重新观测")
    if len(valid) < len(sources):
        cloud_path = cloud_path.with_name("verified_cloud.json")
        points = save_cloud(cloud_path, detection, valid)
    else:
        points = np.asarray(json.loads(cloud_path.read_text(encoding="utf-8"))["pc"], dtype=float)
    return points, cloud_path, list(valid)


def _footprint_center(xy):
    # Average occupied tabletop cells equally to reduce RGB-D sampling density bias.
    cells = np.floor((xy - xy.min(axis=0)) / 0.003).astype(int)
    _, index, counts = np.unique(cells, axis=0, return_inverse=True, return_counts=True)
    return np.average(xy, axis=0, weights=1.0 / counts[index])


def _pinch_geometry(surface, wrist, heading, grip_center, footprint_center, gripper_depth, *, side_margin=0.0):
    # ARX X5: link6 +X along fingers, Y closes, Z across the 16 mm pad.
    # Use the 85 mm open sweep and the contact depth from the X5 profile/mesh.
    finger_points = (surface - wrist) @ heading
    strip = finger_points[(np.abs(finger_points[:, 2]) <= 0.008)
                          & (finger_points[:, 0] >= 0.090) & (finger_points[:, 0] <= 0.1581)]
    if len(strip) < 8:
        return None
    # Measure before clipping to the aperture; otherwise a wide handle can look narrow.
    lo, hi = np.quantile(strip[:, 1], [0.05, 0.95])
    if not (-0.0425 <= lo < -side_margin and side_margin < hi <= 0.0425):
        return None
    width = float((hi - lo) * 1000)
    distance = float(np.linalg.norm(grip_center[:2] - footprint_center) * 1000)
    # In gripper X, a shallow pinch has all observed points out toward the
    # fingertip. Prefer coverage extending behind the intended contact centre.
    inside = max(0.0, (gripper_depth - np.quantile(strip[:, 0], 0.05)) * 1000)
    return {"grip_width_mm": width, "center_offset_mm": distance, "pad_engagement_mm": float(inside)}


def _visible_surface_normals(surface):
    """Estimate unoriented contact normals from observed neighborhoods."""
    # Merge overlapping RGB-D samples, so a densely sampled view cannot
    # dominate either the normal fit or the amount of contact support.
    _, index, counts = np.unique(np.floor(surface / 0.0025).astype(int), axis=0,
                                 return_inverse=True, return_counts=True)
    points = np.zeros((len(counts), 3))
    np.add.at(points, index, surface)
    points /= counts[:, None]
    distances, indices = cKDTree(points).query(points, k=12, distance_upper_bound=0.009)
    valid = np.isfinite(distances)
    neighbors = points[np.minimum(indices, len(points) - 1)]
    count = valid.sum(axis=1)
    centroid = (neighbors * valid[..., None]).sum(axis=1) / count[:, None]
    local = (neighbors - centroid[:, None, :]) * valid[..., None]
    variances, axes = np.linalg.eigh(local.transpose(0, 2, 1) @ local)
    stable = (count >= 6) & (variances[:, 1] > 1e-6) & (variances[:, 0] <= 0.45 * variances[:, 1])
    return points, np.where(stable[:, None], axes[:, :, 0], 0.0)


def _opposed_contact_support(points, normals, wrist, heading):
    """Return the width and amount of observed contact across the two jaw pads."""
    local = (points - wrist) @ heading
    x, y, z = local.T
    pad = (np.abs(z) <= 0.008) & (x >= 0.090) & (x <= 0.1581)
    if pad.sum() < 8:
        return None
    low, high = np.quantile(y[pad], [0.05, 0.95])
    if not (-0.0425 <= low <= -0.002 and 0.002 <= high <= 0.0425):
        return None

    # Faces roughly facing the jaws count as evidence. A horizontal patch
    # crossing the closing axis is insufficient on its own.
    facing = pad & (np.abs(normals @ heading[:, 1]) >= 0.5)
    left = facing & (y < 0) & (y <= low + 0.005)
    right = facing & (y > 0) & (y >= high - 0.005)
    if min(left.sum(), right.sum()) < 2:
        return None
    left_xz = local[left][:, [0, 2]]
    right_xz = local[right][:, [0, 2]]
    separation, right_index = cKDTree(right_xz).query(left_xz)
    paired = separation <= 0.006
    if paired.sum() < 2:
        return None

    # Require a local observed surface connecting the two contact patches.
    # A gap between unrelated patches must not imply material between them.
    nearby = ((np.abs(z) <= 0.019) & (x >= 0.085) & (x <= 0.1631)
              & (y >= low - 0.006) & (y <= high + 0.006))
    edges = cKDTree(local[nearby]).query_pairs(0.0055, output_type="ndarray")
    nearby_count = int(nearby.sum())
    graph = coo_matrix((np.ones(len(edges)), edges.T), shape=(nearby_count, nearby_count))
    _, labels = connected_components(graph, directed=False)
    component = np.full(len(points), -1)
    component[nearby] = labels
    paired &= component[left] == component[right][right_index]
    midpoints = (left_xz[paired] + right_xz[right_index[paired]]) / 2
    contact_cells = np.unique(np.floor(midpoints / 0.004).astype(int), axis=0)
    if len(contact_cells) < 2:
        return None
    return float((high - low) * 1000), len(contact_cells)


def _rank_taller_grasps(indexed, surface, table_pose, tabletop_frame, gripper_depth):
    observed, normals = _visible_surface_normals(surface)
    footprint_center = _footprint_center(observed[:, :2])
    bottom, top = np.quantile(observed[:, 2], [0.025, 0.975])
    height = top - bottom
    preferred = []
    fallback = []
    for rank, candidate in indexed:
        pose = np.asarray(candidate["grasp_pose"], dtype=float)
        heading = tabletop_frame.T @ Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        wrist = (pose[:3] - table_pose[:3]) @ tabletop_frame
        grip_center = wrist + gripper_depth * heading[:, 0]
        # Strongly vertical closing directions often pinch a rim from the top.
        contacts = (_opposed_contact_support(observed, normals, wrist, heading)
                    if height > 0 and abs(heading[2, 1]) <= 0.55 else None)
        if contacts is None:
            fallback.append((rank, candidate, wrist, heading, grip_center))
            continue
        width, pairs = contacts
        fraction = float((grip_center[2] - bottom) / height)
        center_offset = float(np.linalg.norm(grip_center[:2] - footprint_center) * 1000)
        # Compare centre offset, width, and vertical distance from mid-height
        # in millimetres. A central-height grasp takes precedence over a rim.
        height_offset = abs(fraction - 0.5) * height * 1000
        cost = center_offset + width + 0.6 * height_offset
        key = (not 0.2 <= fraction <= 0.8, round(cost), -candidate["score"], rank)
        metrics = {"grip_width_mm": width, "center_offset_mm": center_offset,
                   "grasp_height_fraction": float(np.clip(fraction, 0, 1)),
                   "contact_pair_count": pairs}
        preferred.append((key, rank, {**candidate, **metrics}, None))
    ranked = [(rank, candidate, error) for _, rank, candidate, error in sorted(preferred)]
    shape = {"shape": "tall", "height_m": float(height), "supported_candidates": len(preferred)}
    if not preferred and height > 0.016:
        # An unusually narrow flat part can also enter this branch. Preserve
        # the model order on such parts and whenever stronger support exists.
        weak = []
        for rank, candidate, wrist, heading, grip_center in fallback:
            metrics = _pinch_geometry(observed, wrist, heading, grip_center, footprint_center, gripper_depth,
                                      side_margin=0.002)
            # Prefer visible geometry straddling the closing axis within the
            # aperture. This is a cue, not confirmed contact or a filled gap.
            cost = 0
            if metrics:
                cost = metrics["center_offset_mm"] + metrics["grip_width_mm"] / 4
                cost += 40 * (1 - np.clip(candidate["score"], 0, 1))
            key = (metrics is None, round(cost), -candidate["score"], rank)
            weak.append((key, rank, candidate))
        return [(rank, candidate, None) for _, rank, candidate in sorted(weak)], shape
    return ranked + [(rank, candidate, None) for rank, candidate, *_ in fallback], shape


def rank_candidates(candidates, points, table, gripper_depth, *, arm_options=None):
    """Rank grasps by measured support in the tabletop frame."""
    indexed = [(i, c) for i, c in enumerate(candidates, 1) if arm_options is None or arm_options[i - 1]]
    generic = [(i, c, None) for i, c in indexed]
    table_pose = np.asarray(table["table_pose_world"], dtype=float)
    tabletop_frame = Rotation.from_quat(np.roll(table_pose[3:], -1)).as_matrix()
    height = float(table["table_dims_m"][2]) / 2
    local = (points - table_pose[:3]) @ tabletop_frame
    surface = local[local[:, 2] > height + 0.002]
    if len(surface) < 12:
        return generic, None

    center = np.median(surface[:, :2], axis=0)
    xy = surface[:, :2] - center
    _, spread, axes = np.linalg.svd(xy, full_matrices=False)
    major_span, minor_span = np.ptp(np.quantile(xy @ axes.T, [0.05, 0.95], axis=0), axis=0)
    thickness = float(np.quantile(surface[:, 2], 0.95) - height)
    if minor_span <= 0:
        return generic, None
    if minor_span < 2 * thickness:
        return _rank_taller_grasps(indexed, surface, table_pose, tabletop_frame, gripper_depth)
    elongated = spread[0] >= 2 * spread[1] and major_span > 0
    footprint_center = _footprint_center(surface[:, :2])
    engagement_goal = np.clip((thickness * 1000 - 12) / 2, 0, 10)
    preferences = []
    for rank, candidate in indexed:
        pose = np.asarray(candidate["grasp_pose"], dtype=float)
        orient = Rotation.from_quat(np.roll(pose[3:], -1)).as_matrix()
        heading = tabletop_frame.T @ orient
        closing_xy = heading[:2, 1]
        norm = np.linalg.norm(closing_xy)
        if heading[2, 0] > -0.90 or norm < 1e-6:
            continue
        # For X5 local +X points through the grip and Y closes its jaws.
        error = None
        if elongated:
            error = float(np.degrees(np.arcsin(np.clip(abs(closing_xy @ axes[0]) / norm, 0., 1.))))
            if error > 15:
                continue
        wrist = (pose[:3] - table_pose[:3]) @ tabletop_frame
        grip_center = wrist + gripper_depth * heading[:, 0]
        metrics = _pinch_geometry(surface, wrist, heading, grip_center, footprint_center, gripper_depth)
        if metrics is None:
            # Keep uncertain poses available after poses with bilateral depth support.
            cost = float(np.linalg.norm(grip_center[:2] - footprint_center) * 1000)
        else:
            cost = metrics["center_offset_mm"] + metrics["grip_width_mm"] / 2
            # Penalize a pinch near the tips when the object is thick enough
            # for the pads to engage further. Keep the preference modest on
            # very thin parts, where a small absolute depth is expected.
            cost += max(0, engagement_goal - metrics["pad_engagement_mm"])
            cost += min(3.0, engagement_goal) * (1.0 - np.clip(candidate["score"], 0, 1))
            candidate = {**candidate, **metrics}
        # Sub-millimetre differences in the same pinch site do not distinguish wrist flips.
        key = (metrics is None, round(cost), -candidate["score"], rank)
        preferences.append((key, rank, candidate, error))

    if not elongated and not any("grip_width_mm" in c for _, _, c, _ in preferences):
        return generic, None
    preferred = [(rank, candidate, error) for _, rank, candidate, error in sorted(preferences)]
    shape = {"shape": "thin_elongated" if elongated else "thin", "height_m": thickness,
             "short_span_m": float(minor_span), "supported_candidates": sum("grip_width_mm" in c for _, c, _ in preferred)}
    if elongated:
        shape.update(long_axis_world=(tabletop_frame[:, :2] @ axes[0]).tolist(), crosswise_candidates=len(preferred))
    shape["top_grasp_candidates"] = len(preferred)
    preferred_ids = {rank for rank, _, _ in preferred}
    fallback = [item for item in generic if item[0] not in preferred_ids]
    return preferred + fallback, shape


def candidate_page(ctx, batch):
    """Show only arm/candidate pairs with a positive IK result for both endpoints."""
    pool = batch["candidates"]
    while batch["next_index"] < len(pool):
        start = batch["next_index"]
        chunk = pool[start:start + batch["page_size"]]
        records = [ctx.candidates[item["candidate_id"]] for item in chunk]
        passed = [set() for _ in chunk]
        for arm in ("left_arm", "right_arm"):
            indices = [i for i, record in enumerate(records) if arm in record["geometric_arms"]]
            if indices:
                feasible = endpoint_ik_mask(ctx.task_env, arm, [records[i]["candidate"] for i in indices])
                for i, ok in zip(indices, feasible, strict=True):
                    if ok:
                        passed[i].add(arm)
        page = []
        for item, record, valid in zip(chunk, records, passed, strict=True):
            choices = [arm for arm in record["geometric_arms"] if arm in valid]
            record["ik_arms"] = choices
            if choices:
                page.append({**item, "ik_arms": choices})
        batch["next_index"] += len(chunk)
        batch["ik_candidate_count"] += len(page)
        ctx.log(f"双臂端点 IK：已检查 {batch['next_index']}/{len(pool)} 个候选，本组有 {len(page)} 个可选")
        if page:
            remaining = len(pool) - batch["next_index"]
            best = page[0]
            arm = best["ik_arms"][0]
            arm_label = "左臂" if arm == "left_arm" else "右臂"
            detail = ""
            if "grip_width_mm" in best:
                detail = f"，预计夹持宽 {best['grip_width_mm']} mm，距可见轮廓中心 {best['center_offset_mm']} mm"
            if "contact_pair_count" in best:
                detail += (f"，位于可见高度的 {best['grasp_height_fraction']:.0%}，"
                           f"匹配到 {best['contact_pair_count']} 处双侧接触区域")
            ctx.log(f"推荐{arm_label}使用抓姿 {best['candidate_id']}，预抓和抓取位置均有逆解{detail}")
            return {"object_id": batch["object_id"], "grasp_views": batch.get("views", []),
                    "recommended_arm": arm,
                    "recommended_candidate_id": best["candidate_id"], "candidate_count": batch["ik_candidate_count"],
                    "ranked_candidate_count": len(pool), "remaining_unchecked_count": remaining,
                    "remaining_candidate_count": remaining, "candidates": page}
        ctx.pump()
    if batch["ik_candidate_count"]:
        raise ValueError("本次观测的抓姿已检查完，可使用此前返回的候选及其 ik_arms")
    raise ValueError(f"双臂均未找到能同时解出预抓和抓取端点 IK 的候选，共检查 {len(pool)} 个。可重新观察并生成候选")


def generate_grasp_pose(ctx, object_id):
    measurement = ctx.measurements.get(object_id)
    if measurement is None:
        raise ValueError(f"需要先测量物体 {object_id}")
    physics_steps = ctx.playback.steps if ctx.playback is not None else 0
    if (ctx.observation is None or ctx.observation["directory"] != measurement["observation_dir"]
            or ctx.observation["physics_steps"] != physics_steps):
        raise ValueError("当前观测已过期，请重新观察并测量目标")
    if "grasp_batch" in measurement:
        return candidate_page(ctx, measurement["grasp_batch"])

    points, cloud_path, views = verify_observation_target(ctx, object_id, measurement["cloud_path"])
    layout = ctx.task_env.scene_manager.layout_manager
    target_label = "target"
    target = layout.get_scene_object(0, layout.get_instance_name(0, target_label))
    vertices = np.asarray(target.local_collision_vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError("目标缺少可用的碰撞网格")
    target_pose = bottle_pose(layout, target_label)
    ctx.report.setdefault("target_start_world_m", target_pose[:3, 3].tolist())

    manager = ctx.task_env.robot_manager
    arm_models = {}
    for name in ("left_arm", "right_arm"):
        robot = manager.get_robot_by_arm_name(name)
        base = manager.get_link_pose(robot, robot.base_link, env_idx_list=[0], is_relative=False)[0]
        geometry = None
        planner = manager.planner[robot.robot_name]
        kinematics = planner.robot_cfg["robot_cfg"]["kinematics"]
        if (robot.robot_name == "x5" and robot.base_link == kinematics.get("base_link")
                and robot.ee_link_name == "link6" and robot.ee_link_name in kinematics["tool_frames"]
                and np.allclose(planner.frame_bias, 0)):
            geometry = read_arm_geometry(kinematics.get("urdf_path"), robot.base_link, robot.ee_link_name)
        arm_models[name] = geometry, np.asarray(base)

    center = np.median(points, axis=0)
    recommended_arm = min(arm_models, key=lambda name: np.linalg.norm(arm_models[name][1][:3] - center))
    alignment = align_table(ctx.task_env, recommended_arm)
    directory = Path(tempfile.mkdtemp(prefix="grasp_", dir=ctx.run_dir))
    alignment_file = directory / "table.json"
    alignment_file.write_text(json.dumps(alignment, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                              encoding="utf-8")
    candidates_file = directory / "grasp_candidates.json"
    ctx.run_worker((ctx.project / "5_references/GraspGenX/.venv/bin/python",
                    ctx.project / "2_harness/generate_grasp_pose.py", "--point-cloud", cloud_path,
                    "--output", candidates_file, "--planner", "graspmoe", "--table-alignment", alignment_file,
                    "--adjust-tabletop"))
    candidates = load_candidates(candidates_file)
    adjusted = sum(candidate.get("table_adjustment_m", 0) > 0 for candidate in candidates)
    ctx.log(f"GraspGenX：{len(candidates)} 个候选通过桌面筛选，自适应修正 {adjusted} 个")
    depth = ctx.task_env.robot_manager.get_robot_by_arm_name(recommended_arm).gripper_bias
    arm_options = candidate_arm_options(candidates, arm_models, recommended_arm)
    in_range = sum(bool(arms) for arms in arm_options)
    ctx.log(f"双臂几何初筛：{in_range}/{len(candidates)} 个候选进入抓姿排序")
    if not in_range:
        raise ValueError("所有候选的预抓或抓取位置均超出相应机械臂的几何范围，可重新观察并生成候选")
    screened, stats = screen_grasps(ctx, candidates, arm_options, target_label)
    stats.update(object_id=object_id, physics_steps=physics_steps)
    ctx.report.setdefault("endpoint_checks", []).append(stats)
    for name, reason in stats["skipped_arms"].items():
        ctx.log(f"跳过 {name} 夹指端点初筛，保留完整轨迹检查 · {reason}")
    ctx.log(f"夹指端点初筛 · {stats['checked_pairs']} 组机械臂与抓姿中，"
            f"{stats['blocked_pairs']} 组存在重叠，剩余 {stats['remaining_candidates']} 个候选")
    # The nominal endpoint may differ slightly from the final IK solution.
    # Never declare a whole object impossible based on this approximation.
    if stats["remaining_candidates"]:
        arm_options = screened
    else:
        ctx.log("端点初筛全部重叠，保留原候选，由完整轨迹复核决定是否可执行")
    ranked, shape = rank_candidates(candidates, points, alignment, depth, arm_options=arm_options)
    if shape:
        ctx.report["grasp_geometry"] = shape
        if shape["shape"] == "tall":
            ctx.log(f"抓姿排序：{shape['supported_candidates']} 个候选有可观测的双侧局部支撑，"
                    "优先考虑靠近中段和中心的窄抓姿")
        else:
            ctx.log(f"抓姿排序：优先检查 {shape['top_grasp_candidates']} 个薄件顶抓候选，"
                    f"其中 {shape['supported_candidates']} 个可估计局部夹持宽度")

    summaries = []
    offset = max(ctx.candidates, default=0)
    for preference, (rank, candidate, angle_error) in enumerate(ranked, 1):
        candidate_id = offset + rank
        ctx.candidates[candidate_id] = {
            "candidate": candidate,
            "angle_error": angle_error,
            "geometric_arms": arm_options[rank - 1],
            "ik_arms": [],
            "object_id": object_id,
            "physics_steps": physics_steps,
            "preference": preference,
        }
        summary = {"candidate_id": candidate_id, "rank": preference, "score": round(candidate["score"], 3)}
        if "grip_width_mm" in candidate:
            summary.update(grip_width_mm=round(candidate["grip_width_mm"], 1),
                           center_offset_mm=round(candidate["center_offset_mm"], 1))
        if "contact_pair_count" in candidate:
            summary.update(grasp_height_fraction=round(candidate["grasp_height_fraction"], 2),
                           contact_pair_count=candidate["contact_pair_count"])
        if angle_error is not None:
            summary["crosswise_error_deg"] = round(angle_error, 1)
        summaries.append(summary)

    thin_supported = shape and shape["shape"] != "tall" and shape["supported_candidates"]
    batch = {"object_id": object_id, "candidates": summaries, "next_index": 0, "ik_candidate_count": 0,
             "views": views, "shape": shape["shape"] if shape else None,
             "page_size": 4 if thin_supported else 8}
    measurement.update(target_label=target_label, initial_target_pose=target_pose, vertices=vertices, grasp_batch=batch)
    ctx.report["grasp_candidates_file"] = str(candidates_file)
    ctx.report["grasp_views"] = views
    return candidate_page(ctx, batch)
