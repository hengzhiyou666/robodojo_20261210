"""Verify a 30 mm loaded lift after reproducing a successful RoboDojo grasp."""

import argparse
import json
import os
from pathlib import Path
from subprocess import CalledProcessError

import numpy as np
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation

from align_table import align_table, run_bottle_episode
from check_motion import (fixed_table_mount_spheres, plan_segment, recheck_segment,
                          start_table_contacts, temporarily_mask_mount_spheres)
from check_scene_clearance import collect_hits, finger_box, first_overlap, path_geometry, under
from replay_open_approach import bottle_positions, head_frame
from verify_sim_gripper_close import contact_loads, finger_loads, load_inputs, reproduce_close


LIFT_M = 0.030
JAW_STEP_M = 0.00025
JAW_MAX_CORRECTION_M = 0.0015
JAW_LOAD_MIN_N = 3.0
JAW_LOAD_MAX_FOR_CORRECTION_N = 6.0
JAW_CORRECTION_COOLDOWN_STEPS = 8


def read_close(path, rgbd):
    previous = json.loads(path.read_text(encoding="utf-8"))
    approach = Path(previous["approach_report"])
    _, original, _, _ = load_inputs(approach, rgbd)
    if not previous["passed"] or previous["candidate_rank"] != original["candidate_rank"]:
        raise ValueError("需要与接近报告匹配且已通过的闭爪报告")
    return previous, approach


def transform_points(pose, points):
    return points @ pose[:3, :3].T + pose[:3, 3]


def payload_boxes(vertices, slices=8):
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


def payload_scene_overlaps(query, pose, center, half, excluded, slices):
    import carb

    xyzw = Rotation.from_matrix(pose[:3, :3]).as_quat()

    def blocked_hits(box_center, box_half):
        hits = collect_hits(query.overlap_box, carb.Float3(*box_half),
                            carb.Float3(*transform_points(pose, box_center)), carb.Float4(*xyzw))
        return {pair for pair in hits if not any(under(path, root) for path in pair for root in excluded)}

    coarse = blocked_hits(center, half)
    if not coarse:
        return coarse
    for sub_center, sub_half in slices:
        hits = blocked_hits(sub_center, sub_half)
        if hits:
            return hits
    return set()


def bottle_pose(layout, label):
    from utils.transformer import pose_to_matrix

    values = np.concatenate(layout.get_instance_pose(0, label=label, relative=False))
    if not np.isfinite(values).all():
        raise ValueError("无法读取目标物体的刚体位姿")
    return pose_to_matrix(values)


class LiftPathError(ValueError):
    """The requested lift path failed a check; another endpoint can be tried."""


def check_lift_displacement(offsets, angles, lift_m, max_xy_m, xy_offset_m):
    if not np.isfinite(offsets).all() or not np.isfinite(angles).all():
        raise LiftPathError("抬升轨迹包含无效的末端位姿")
    if xy_offset_m is None:
        # The standalone bottle test specifically measures a vertical lift.
        if np.max(np.linalg.norm(offsets[:, :2], axis=1)) > max_xy_m:
            raise LiftPathError("抬升途中末端偏离竖直路径")
    elif np.linalg.norm(offsets[-1, :2] - xy_offset_m) > max_xy_m:
        raise LiftPathError("末端未到达所请求的抬升 XY 终点")
    if np.max(angles) > np.deg2rad(3):
        raise LiftPathError("抬升途中末端姿态偏转超过 3°")
    if np.any(np.diff(offsets[:, 2]) < -0.0002):
        raise LiftPathError("抬升途中末端高度回落超过每步 0.2 mm")
    if abs(offsets[-1, 2] - lift_m) > 0.002:
        raise LiftPathError(f"抬升终点未达到预定高度 {lift_m * 1000:.0f} mm（容差 2 mm）")


def plan_lift(task_env, arm, clearance, vertices, initial_bottle, minimum_command, *,
              lift_m=LIFT_M, max_xy_m=0.005, xy_offset_m=None):
    from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg
    from omni.physx import get_physx_scene_query_interface
    from utils.transformer import pose_to_matrix

    manager = task_env.robot_manager
    planner = manager.planner[arm.robot_name]
    alignment = align_table(task_env, arm.arm_name)
    joints = manager.get_joint(arm, env_idx_list=[0])[0]
    base = pose_to_matrix(alignment["arm_base_pose_world"])
    current_pose = manager.get_link_pose(arm, arm.ee_link_name, env_idx_list=[0])[0]
    initial_tool = pose_to_matrix(current_pose)
    goal = current_pose.copy()
    if xy_offset_m is not None:
        xy_offset_m = np.asarray(xy_offset_m, dtype=float)
        if xy_offset_m.shape != (2,) or not np.isfinite(xy_offset_m).all():
            raise ValueError("世界系 XY 偏移必须为两个有限数值（米）")
        goal[:2] += xy_offset_m
    goal[2] += lift_m
    contacts = start_table_contacts(planner, joints, alignment, arm.base_link)
    mounts = fixed_table_mount_spheres(manager, arm, planner, alignment, contacts)
    if contacts and not mounts:
        raise ValueError("抬升起点的机械臂碰撞球与桌板重叠")
    with temporarily_mask_mount_spheres(planner.motion_planner, mounts):
        segment = plan_segment(planner, joints, goal, alignment["arm_base_pose_world"])
    if segment["status"] != "success":
        raise LiftPathError(f"抬升轨迹未通过 cuRobo 检查: {segment['reason']}")
    validator = RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
        robot_config=planner.motion_planner.config.trajopt_solver_config.robot_config,
        device_cfg=planner.device_cfg,
    ))
    segment = recheck_segment(segment, planner, validator, alignment, mounts)
    if segment["status"] != "success":
        raise LiftPathError(f"抬升轨迹未通过 cuRobo 检查: {segment['reason']}")

    # Replay slower than the planned speed, and check the interpolated knots too.
    original = np.asarray(segment["position"], dtype=float)
    velocity = np.asarray(segment["velocity"], dtype=float)
    if len(original) < 2:
        raise LiftPathError("抬升规划未产生有效位移")
    samples = np.linspace(0, len(original) - 1, 2 * len(original) - 1)
    knots = np.arange(len(original))
    positions = np.stack([np.interp(samples, knots, q) for q in original.T], axis=1)
    velocities = np.stack([np.interp(samples, knots, v) for v in velocity.T], axis=1) / 2
    validated = recheck_segment({"status": "success", "position": positions, "diagnostics": {}},
                                planner, validator, alignment, mounts)
    if validated["status"] != "success":
        raise LiftPathError(f"抬升插值轨迹未通过复核: {validated['reason']}")
    spheres, tool, links = path_geometry(planner, arm, positions, base)
    offsets = tool[:, :3, 3] - initial_tool[:3, 3]
    angles = Rotation.from_matrix(initial_tool[:3, :3].T @ tool[:, :3, :3]).magnitude()
    check_lift_displacement(offsets, angles, lift_m, max_xy_m, xy_offset_m)

    roots, label, finger_paths = clearance
    arm_root = next(iter(finger_paths.values())).rsplit("/", 1)[0]
    query = get_physx_scene_query_interface()
    fingers = {}
    jaw_positions = manager.get_end_effector_real_val(arm, env_idx_list=[0])[0]
    for link, actual_q in zip(arm.gripper_finger_links, jaw_positions, strict=True):
        world_from_finger = pose_to_matrix(manager.get_link_pose(arm, link, env_idx_list=[0])[0])
        tool_from_finger = np.linalg.solve(initial_tool, world_from_finger)
        center, half = finger_box(task_env.sim.scene.stage, finger_paths[link])
        # The ARX X5 fingers translate inward along opposite tool-Y axes.
        inward = np.array([0., -np.sign(tool_from_finger[1, 3]), 0.])
        stroke = tool_from_finger[:3, :3].T @ inward * max(0., actual_q - minimum_command)
        fingers[link] = (tool_from_finger, center + stroke / 2, half + np.abs(stroke) / 2)
    overlap = first_overlap(query, spheres, links, tool, fingers, roots, arm_root, arm.base_link,
                            allowed_pairs={(link, label) for link in fingers})
    if overlap["hits"]:
        raise LiftPathError(f"抬升第 {overlap['checked_waypoints']} 个采样点的机械臂存在重叠: {overlap['hits'][0]}")

    tool_from_bottle = np.linalg.solve(initial_tool, initial_bottle)
    table_top = alignment["table_top_center_world_m"][2]
    initial_gap = transform_points(initial_bottle, vertices)[:, 2].min() - table_top
    lo, hi = vertices.min(axis=0), vertices.max(axis=0)
    center, half = (lo + hi) / 2, np.maximum((hi - lo) / 2, 1e-5)
    slices = payload_boxes(vertices)
    excluded = (roots[label], roots["table"], arm_root)
    for index, (bottle, row) in enumerate(zip(tool @ tool_from_bottle, spheres)):
        gap = transform_points(bottle, vertices)[:, 2].min() - table_top
        if gap < min(-0.002, initial_gap - 0.001):
            raise LiftPathError(f"抬升第 {index + 1} 个采样点的目标物体底部压入桌面")
        hits = payload_scene_overlaps(query, bottle, center, half, excluded, slices)
        if hits:
            collision, _ = min(hits)
            raise LiftPathError(f"抬升第 {index + 1} 个采样点的目标物体分段碰撞盒与 {collision} 重叠")
        # The arm's live geometry is still at the start. Check the virtual moving
        # arm against the virtual payload using cuRobo spheres and the same hull cover.
        local_centers = (row[:, :3] - bottle[:3, 3]) @ bottle[:3, :3]
        for sub_center, sub_half in slices:
            distances = np.linalg.norm(np.maximum(np.abs(local_centers - sub_center) - sub_half, 0), axis=1)
            overlap = np.flatnonzero(row[:, 3] - distances > 0.001)
            if len(overlap):
                raise LiftPathError(f"抬升第 {index + 1} 个采样点的目标物体分段碰撞盒与 {links[overlap[0]]} 碰撞球重叠")
    return positions, velocities, initial_tool, tool_from_bottle, table_top


def target_contacts(pairs, target, table, fingers):
    table_force = 0.0
    other = []
    for actors, colliders, force in pairs:
        for side in (0, 1):
            if force < 0.20 or not (under(actors[side], target) or under(colliders[side], target)):
                continue
            peer = actors[1 - side], colliders[1 - side]
            if any(under(path, table) for path in peer):
                table_force += force
            elif not any(under(path, finger) for path in peer for finger in fingers.values()):
                other.append({"actor": peer[0], "collider": peer[1], "normal_force_n": force})
    return table_force, other


def run_lift(task_env, close, roots, video_path, fixed_command=None):
    from omni.physx import get_physx_simulation_interface
    from utils.save_file import VideoStreamWriter
    from utils.transformer import pose_to_matrix

    manager = task_env.robot_manager
    right = manager.get_robot_by_arm_name("right_arm")
    left = manager.get_robot_by_arm_name("left_arm")
    label, finger_paths = close["target_label"], close["finger_prim_paths"]
    target, table = close["target_prim_path"], roots["table"]
    initial_command = close["samples"][-1]["command_m"]
    force_feedback = fixed_command is None
    command = initial_command if force_feedback else fixed_command
    minimum_command = max(0.014, initial_command - JAW_MAX_CORRECTION_M)
    if not force_feedback and not minimum_command <= command <= initial_command:
        raise ValueError(f"固定夹指目标须在 {minimum_command * 1000:.2f}–{initial_command * 1000:.2f} mm 内")
    layout = task_env.scene_manager.layout_manager
    obj = layout.get_scene_object(0, layout.get_instance_name(0, label))
    vertices = np.asarray(obj.local_collision_vertices, dtype=float)
    if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
        raise ValueError("目标瓶缺少可用的碰撞网格顶点")
    simulation = get_physx_simulation_interface()
    dt = task_env.sim.physics_dt
    left_q = manager.get_joint(left, env_idx_list=[0])[0]
    right_gripper_key = manager.process_name(right.gripper_name)
    commands = {
        manager.process_name(left.arm_name): {"position": left_q, "velocity": np.zeros_like(left_q)},
        manager.process_name(left.gripper_name): {"position": [left.gripper_scale[1]] * 2, "velocity": [0., 0.]},
        right_gripper_key: {"position": [command] * 2, "velocity": [0., 0.]},
    }
    right_key = manager.process_name(right.arm_name)
    preload_steps = 0
    bottle_before_preload = bottle_pose(layout, label)
    if not force_feedback:
        print(f"[lift] 固定夹指目标 {command * 1000:.2f} mm，先静止预紧", flush=True)
        right_q = manager.get_joint(right, env_idx_list=[0])[0]
        commands[right_key] = {"position": right_q, "velocity": np.zeros_like(right_q)}
        increments = int(np.ceil(round((initial_command - command) / JAW_STEP_M, 8)))
        ramp = np.repeat(np.linspace(initial_command, command, increments + 1)[1:], 4)
        settle = np.full(round(0.1 / dt), command)
        for opening in np.concatenate((ramp, settle)):
            commands[right_gripper_key]["position"] = [opening] * 2
            manager.control_manager.push([0], [[commands]])
            task_env.step(env_idx_list=[0], decimation=1)
            preload_steps += 1
    start_bottle = bottle_pose(layout, label)
    start_neighbors = np.delete(bottle_positions(task_env), int(label.removeprefix("bottle")), axis=0)
    q, qd, start_tool, tool_from_bottle, table_top = plan_lift(
        task_env, right, (roots, label, finger_paths), vertices, start_bottle,
        minimum_command if force_feedback else command,
    )
    movement_steps = len(q) - 1
    hold_steps = round(0.2 / dt)
    print(f"[lift] 轨迹和夹持瓶体已复核，共 {movement_steps} 个抬升步，随后保持 {hold_steps} 步", flush=True)
    video = None
    stop = None
    history = []
    loss_steps = 0
    low_load_steps = 0
    adjustments = []
    try:
        rgb = head_frame(task_env)
        video = VideoStreamWriter(str(video_path), *rgb.shape, fps=1 / (10 * dt))
        video.append(rgb)
        for tick in range(1, movement_steps + hold_steps + 1):
            index = min(tick, movement_steps)
            commands[right_gripper_key]["position"] = [command] * 2
            commands[right_key] = {"position": q[index],
                                   "velocity": qd[index] if tick <= movement_steps else np.zeros_like(qd[index])}
            manager.control_manager.push([0], [[commands]])
            task_env.step(env_idx_list=[0], decimation=1)
            pairs = list(contact_loads(simulation, dt))
            loads, finger_hits = finger_loads(pairs, finger_paths, target)
            table_force, bottle_hits = target_contacts(pairs, target, table, finger_paths)
            tool = pose_to_matrix(manager.get_link_pose(right, right.ee_link_name, env_idx_list=[0])[0])
            bottle = bottle_pose(layout, label)
            relative = np.linalg.solve(tool, bottle)
            slip = float(np.linalg.norm(relative[:3, 3] - tool_from_bottle[:3, 3]))
            rotation_error = float(np.degrees(Rotation.from_matrix(tool_from_bottle[:3, :3].T @ relative[:3, :3]).magnitude()))
            bottom = float(transform_points(bottle, vertices)[:, 2].min() - table_top)
            rise = float(bottle[2, 3] - start_bottle[2, 3])
            tool_rise = float(tool[2, 3] - start_tool[2, 3])
            q_error = float(np.max(np.abs(manager.get_joint(right, env_idx_list=[0])[0] - q[index])))
            actual_jaws = manager.get_end_effector_real_val(right, env_idx_list=[0])[0]
            if (not np.isfinite([q_error, slip, rotation_error, bottom, rise, tool_rise]).all()
                    or not np.isfinite(actual_jaws).all()):
                raise ValueError("抬升过程中读到无效的物理状态")
            history.append({"tick": tick, "bottle_rise_m": rise, "tool_rise_m": tool_rise,
                            "bottle_bottom_above_table_m": bottom, "tool_relative_slip_m": slip,
                            "tool_relative_rotation_deg": rotation_error, "normal_force_n": loads,
                            "target_table_force_n": table_force, "joint_error_rad": q_error,
                            "gripper_command_m": command, "finger_joint_positions_m": actual_jaws.tolist()})
            bilateral = min(loads.values()) >= 0.20
            loss_steps = 0 if bilateral else loss_steps + 1
            neighbors = np.delete(bottle_positions(task_env), int(label.removeprefix("bottle")), axis=0)
            if finger_hits or bottle_hits:
                stop = {"reason": "unexpected_contact", "contacts": finger_hits + bottle_hits}
            elif q_error > 0.10 or (force_feedback and max(loads.values()) > 12.0):
                stop = {"reason": "force_or_joint_tracking_limit"}
            elif force_feedback and slip > 0.005:
                stop = {"reason": "bottle_slipped", "slip_m": slip}
            elif force_feedback and rotation_error > 5:
                stop = {"reason": "bottle_rotated", "rotation_deg": rotation_error}
            elif force_feedback and loss_steps >= 10:
                stop = {"reason": "bilateral_contact_lost", "consecutive_steps": loss_steps}
            elif np.max(np.linalg.norm(neighbors - start_neighbors, axis=1)) > 0.003:
                stop = {"reason": "another_bottle_moved"}
            elif tick > movement_steps and ((force_feedback and (not bilateral or table_force >= 0.20)) or rise < 0.025
                                            or bottom < 0.020 or abs(tool_rise - LIFT_M) > 0.003):
                stop = {"reason": "target_did_not_hold_above_table"}
            if tick % 10 == 0 or stop or tick == movement_steps + hold_steps:
                video.append(head_frame(task_env))
            if stop:
                stop.update(tick=tick, normal_force_n=loads, gripper_command_m=command)
                break
            if not force_feedback:
                continue
            # The fixed jaw command can unload during lift. Take small symmetric
            # steps while both pads are still in contact and allow time to settle.
            weak_contact = bilateral and min(loads.values()) < JAW_LOAD_MIN_N
            low_load_steps = low_load_steps + 1 if weak_contact else 0
            last_adjustment = adjustments[-1]["tick"] if adjustments else 0
            can_tighten = (low_load_steps >= 3 and max(loads.values()) < JAW_LOAD_MAX_FOR_CORRECTION_N and slip < 0.003
                           and tick - last_adjustment >= JAW_CORRECTION_COOLDOWN_STEPS
                           and command > minimum_command + 1e-8 and tick < movement_steps + hold_steps)
            if can_tighten:
                command = max(minimum_command, command - JAW_STEP_M)
                adjustments.append({"tick": tick, "next_gripper_command_m": command, "normal_force_n": loads})
                low_load_steps = 0
                print(f"[lift] 第 {tick} 步接触力回落，夹指目标调到 {command * 1000:.2f} mm", flush=True)
    finally:
        if video is not None:
            video.close(announce=False)
    return {"passed": stop is None, "stop": stop, "target_label": label, "candidate_rank": close["candidate_rank"],
            "force_feedback": force_feedback, "preload_steps": preload_steps,
            "preload_bottle_displacement_m": float(np.linalg.norm(start_bottle[:3, 3] - bottle_before_preload[:3, 3])),
            "initial_gripper_command_m": initial_command, "final_gripper_command_m": command,
            "jaw_adjustments": adjustments, "planned_lift_m": LIFT_M, "planned_steps": movement_steps,
            "hold_steps": hold_steps, "physics_dt_s": dt, "samples": history, "head_video": str(video_path)}


def eval_one_episode(TASK_ENV, model_client):
    output = Path(os.environ["ROBODOJO_P0_REPORT"])
    close_path = Path(os.environ["ROBODOJO_LIFT_CLOSE"])
    rgbd = Path(os.environ["ROBODOJO_CLOSE_RGBD"])
    fixed_mm = os.environ.get("ROBODOJO_LIFT_FIXED_GRIP_MM", "")
    try:
        previous, approach = read_close(close_path, rgbd)
        with reproduce_close(TASK_ENV, approach, rgbd, output.parent) as (close, roots):
            if not close["passed"] or close["target_prim_path"] != previous["target_prim_path"]:
                raise ValueError(f"当前仿真未复现对同一目标的双侧夹持: {close['stop']}")
            print(f"[lift] 已复现候选 {close['candidate_rank']} 对 {close['target_label']} 的双侧夹持", flush=True)
            report = run_lift(TASK_ENV, close, roots, output.with_name("cam_head_lift.mp4"),
                              fixed_command=float(fixed_mm) / 1000 if fixed_mm else None)
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        report = {"passed": False, "error": str(exc)}
    report["close_report"] = str(close_path)
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"[lift] 抬升报告 {output}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--close-report", type=Path, required=True)
    parser.add_argument("--rgbd", type=Path, required=True)
    parser.add_argument("--fixed-grip-mm", type=float, help="固定每侧夹指位置目标，滑移只记录")
    args = parser.parse_args()
    close = args.close_report.resolve()
    rgbd = args.rgbd.resolve()
    try:
        read_close(close, rgbd)
        output = run_bottle_episode(
            __file__, run_prefix="robodojo_lift_", report_name="lift.json", enable_scene_queries=True,
            variables={"ROBODOJO_LIFT_CLOSE": str(close), "ROBODOJO_CLOSE_RGBD": str(rgbd),
                       "ROBODOJO_LIFT_FIXED_GRIP_MM": "" if args.fixed_grip_mm is None else str(args.fixed_grip_mm)},
        )
        report = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, KeyError, RuntimeError, ValueError, CalledProcessError) as exc:
        parser.exit(1, f"[lift] 验收未完成 {exc}\n")
    if not report["passed"]:
        parser.exit(1, f"[lift] 未通过 {report.get('error') or report['stop']}。报告 {output}\n")
    last = report["samples"][-1]
    print(f"[lift] PASS: {report['target_label']} 上升 {last['bottle_rise_m'] * 1000:.1f} mm，"
          f"瓶底离桌 {last['bottle_bottom_above_table_m'] * 1000:.1f} mm。报告 {output}，视频 {report['head_video']}",
          flush=True)


if __name__ == "__main__":
    main()
