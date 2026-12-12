"""Plan and validate one inspection, grasp or lift without advancing physics."""

import json

import numpy as np
from scipy.spatial.transform import Rotation

from align_table import align_table
from check_motion import (fixed_table_mount_spheres, plan_segment, recheck_segment,
                          start_table_contacts, temporarily_mask_mount_spheres)
from check_scene_clearance import finger_box, first_overlap, path_geometry
from verify_sim_lift import LiftPathError, bottle_pose, plan_lift
from tools.perception.observe import current_observation

from .state import (GRIPPER_CLOSED_M, MotionPlan, commanded_aperture, get_arm,
                    get_target, physics_steps)


def _collision_checker(planner):
    from curobo.collision_checking import RobotCollisionChecker, RobotCollisionCheckerCfg

    return RobotCollisionChecker(RobotCollisionCheckerCfg.load_from_config(
        robot_config=planner.motion_planner.config.trajopt_solver_config.robot_config,
        device_cfg=planner.device_cfg,
    ))


def _arm_root(task_env, arm):
    env_prefix = task_env.sim.scene.env_prim_paths[0]
    index = task_env.robot_manager.robot_list.index(arm)
    return f"{env_prefix}/robot{index}"


def _plan_open_paths(ctx, arm, goals, attempt, label=None):
    from utils.transformer import pose_to_matrix

    task_env = ctx.task_env
    manager = task_env.robot_manager
    planner = manager.planner[arm.robot_name]
    alignment = align_table(task_env, arm.arm_name)
    base_pose = alignment["arm_base_pose_world"]
    base = pose_to_matrix(base_pose)
    arm_root = _arm_root(task_env, arm)
    q = manager.get_joint(arm, env_idx_list=[0])[0]
    live_tool = pose_to_matrix(manager.get_link_pose(arm, arm.ee_link_name, env_idx_list=[0])[0])
    fingers = {}
    for link in arm.gripper_finger_links:
        world_finger = pose_to_matrix(manager.get_link_pose(arm, link, env_idx_list=[0])[0])
        fingers[link] = (np.linalg.solve(live_tool, world_finger),
                         *finger_box(task_env.sim.scene.stage, f"{arm_root}/{link}", refine=True))
    table_contacts = start_table_contacts(planner, q, alignment, arm.base_link)
    mounts = fixed_table_mount_spheres(manager, arm, planner, alignment, table_contacts)
    if table_contacts and not mounts:
        raise ValueError("机械臂起点与桌板重叠")

    validator = _collision_checker(planner)
    paths = {}
    for segment_name, goal in goals:
        attempt["stage"] = segment_name
        with temporarily_mask_mount_spheres(planner.motion_planner, mounts):
            segment = plan_segment(planner, q, goal, base_pose, allow_joint_fallback=segment_name == "pregrasp")
        segment = recheck_segment(segment, planner, validator, alignment, mounts)
        diagnostics = segment.get("diagnostics", {})
        attempt.setdefault("solver", {})[segment_name] = diagnostics
        if "joint_fallback" in diagnostics:
            retry = diagnostics["joint_fallback"]
            outcome = "得到轨迹，继续检查场景" if segment["status"] == "success" else "未得到可用轨迹"
            ctx.log(f"预抓位姿轨迹优化失败，改用 {len(retry['attempts'])} 个不同的关节解规划，{outcome}")
        if segment["status"] != "success":
            raise ValueError(f"{segment_name} 轨迹检查失败：{segment['reason']}")

        positions = np.asarray(segment["position"], dtype=float)
        velocities = np.asarray(segment["velocity"], dtype=float)
        if len(positions) < 2:
            raise ValueError(f"{segment_name} 未产生有效轨迹")
        spheres, poses, links = path_geometry(planner, arm, positions, base)
        allowed = {(link, label) for link in fingers} if segment_name == "approach" else ()
        hit = first_overlap(ctx.scene_query, spheres, links, poses, fingers, ctx.roots,
                            arm_root, arm.base_link, allowed)
        if hit["hits"]:
            collision = hit["hits"][0]
            waypoint = hit["first_overlap_index"]
            attempt.update(waypoint=waypoint, collision=collision)
            location = f"（采样点索引 {waypoint}）" if waypoint is not None else ""
            link = collision.get("link") or "机械臂"
            obstacle = collision.get("collision_path") or collision.get("rigid_body_path") or collision["obstacle"]
            raise ValueError(f"{segment_name} 轨迹{location}中 {link} 与 {obstacle} 重叠")
        paths[segment_name] = positions, velocities
        q = positions[-1]
    return paths


def _plan_inspection(ctx, arm, object_id, attempt):
    from utils.transformer import pose_to_matrix
    from .inspection import inspection_poses

    observation = current_observation(ctx)
    measurement = ctx.measurements.get(object_id)
    if not measurement or measurement["observation_id"] != observation["id"]:
        raise ValueError("补看需要当前观测中已测量的 object_id")
    camera = "left_wrist" if arm.arm_name == "left_arm" else "right_wrist"
    if camera not in observation["views"]:
        raise ValueError(f"本次观测缺少 {camera} 的有效标定，请选择其他视角")
    manager = ctx.task_env.robot_manager
    live_tool = pose_to_matrix(manager.get_link_pose(arm, arm.ee_link_name, env_idx_list=[0])[0])
    base = manager.get_link_pose(arm, arm.base_link, env_idx_list=[0])[0][:3]
    table = ctx.task_env.scene_manager._tables[0]
    tabletop = float(table.get_world_pose()[0][2] + table.get_local_scale()[2] / 2)
    points = np.asarray(json.loads(measurement["cloud_path"].read_text(encoding="utf-8"))["pc"])
    with np.load(observation["views"][camera]["rgbd"], allow_pickle=False) as frame:
        poses = inspection_poses(points, live_tool, frame["world_to_camera_optical"],
                                 frame["intrinsic_matrix"], frame["depth_m"].shape[::-1],
                                 base, tabletop)
    if not poses:
        raise ValueError(f"{camera} 未找到能容纳目标的观察位，请换臂或使用当前观测")
    trials = []
    attempt.update(camera=camera, object_id=object_id, inspection_trials=trials)
    for pose in poses:
        trial = {"pose": pose}
        trials.append(trial)
        try:
            paths = _plan_open_paths(ctx, arm, [("inspect", pose)], trial)
        except ValueError as exc:
            trial.update(status="failed", reason=str(exc))
            ctx.pump()
            continue
        trial["status"] = "success"
        ctx.log(f"腕部补看 · {camera} 第 {len(trials)} 个观察位通过轨迹检查")
        return paths
    raise ValueError(f"{camera} 的 {len(trials)} 个观察位均未通过规划，可换臂或使用当前观测。"
                     f"最后一次失败原因为 {trials[-1]['reason']}")


def _check_target_pose(target, current):
    observed = target["initial_target_pose"]
    delta = np.linalg.norm(current[:3, 3] - observed[:3, 3])
    rotation = Rotation.from_matrix(observed[:3, :3].T @ current[:3, :3]).magnitude()
    if delta > 0.008 or rotation > np.deg2rad(5):
        raise ValueError("目标相对生成抓姿时已移动，请重新观察、检测并生成抓姿")


def _plan_pickup_lift(ctx, arm, clearance, vertices, current, aperture, attempt, rise):
    manager = ctx.task_env.robot_manager
    base_xy = manager.get_link_pose(arm, arm.base_link, env_idx_list=[0])[0][:2]
    tool_xy = manager.get_link_pose(arm, arm.ee_link_name, env_idx_list=[0])[0][:2]
    step = min(0.05, rise * 0.5)
    lateral = [(step, 0.0), (-step, 0.0), (0.0, step), (0.0, -step)]
    lateral.sort(key=lambda xy: np.linalg.norm(tool_xy + np.asarray(xy) - base_xy))
    trials = []
    attempt["lift_trials"] = trials
    for dx, dy in [(0.0, 0.0), *lateral]:
        offset = [dx, dy, rise]
        trial = {"offset_world_m": offset}
        trials.append(trial)
        displacement = f"世界系 ΔXYZ = ({dx * 1000:+.0f}, {dy * 1000:+.0f}, {rise * 1000:+.0f}) mm"
        try:
            q, qd, *_ = plan_lift(ctx.task_env, arm, clearance, vertices, current, aperture,
                                  lift_m=rise, max_xy_m=0.012, xy_offset_m=(dx, dy))
        except LiftPathError as exc:
            trial.update(status="failed", reason=str(exc))
            ctx.log(f"抬升规划：{displacement} 未通过，{exc}")
            continue
        trial["status"] = "success"
        ctx.log(f"抬升规划：{displacement} 通过持物轨迹检查")
        return {"lift": (q, qd)}, offset
    reasons = "；".join(dict.fromkeys(trial["reason"] for trial in trials))
    raise ValueError(f"当前抓姿的 {len(trials)} 个抬升终点均未通过检查。{reasons}")


def _untried_grasps(ctx, object_id, steps):
    """Only suggest pairs from already evaluated IK pages at this exact scene state."""
    tried = {(a.get("rank"), a["arm"]) for a in ctx.motion_attempts
             if a["phase"] == "grasp" and a.get("physics_steps") == steps}
    remaining = []
    for cid, record in ctx.candidates.items():
        if record["object_id"] != object_id or record["physics_steps"] != steps:
            continue
        for order, arm in enumerate(record["ik_arms"]):
            if (cid, arm) not in tried:
                remaining.append((record["preference"], order, cid, arm))
    return [(cid, arm) for _, _, cid, arm in sorted(remaining)]


def check_motion(ctx, phase, arm, candidate_id=None, object_id=None):
    """Only plan the requested phase. Nothing moves until move_arm."""
    robot = get_arm(ctx, arm)
    attempt = {"arm": arm, "phase": phase, "physics_steps": physics_steps(ctx)}
    ctx.motion_attempts.append(attempt)
    try:
        return _check_and_store(ctx, phase, robot, candidate_id, attempt, object_id)
    except (ValueError, RuntimeError) as exc:
        attempt.update(status="failed", reason=str(exc))
        if phase == "grasp" and "stage" in attempt:
            target = attempt["object_id"]
            available = _untried_grasps(ctx, target, attempt["physics_steps"])
            if available:
                choices = "、".join(f"candidate_id={cid} arm={name}" for cid, name in available[:3])
                raise ValueError(f"{exc}。本轮尚未尝试的组合有 {choices}") from exc
            batch = ctx.measurements[target]["grasp_batch"]
            if batch["next_index"] < len(batch["candidates"]):
                raise ValueError(f"{exc}。本页已试完，generate_grasp_pose 可查询 {target} 的下一批候选") from exc
            raise ValueError(f"{exc}。当前候选已试完，可尝试不同观察位重新获取点云") from exc
        raise


def _check_and_store(ctx, phase, arm, candidate_id, attempt, requested_object):
    task_env = ctx.task_env
    layout = task_env.scene_manager.layout_manager
    aperture = commanded_aperture(ctx, arm)
    if phase in ("inspect", "grasp"):
        if ctx.grasp_arm is not None:
            raise ValueError(f"{ctx.grasp_arm} 仍处于抓取状态，请先打开该臂的夹爪")
        if not np.isclose(aperture, arm.gripper_scale[1], rtol=0, atol=1e-6):
            raise ValueError(f"观察和预抓取规划需要 {arm.arm_name} 夹爪张开")
    if phase == "inspect":
        if candidate_id is not None or not requested_object:
            raise ValueError("补看只需要 arm 和当前已测量的 object_id，请勿提供 candidate_id")
        object_id = requested_object
        current = None
        paths = _plan_inspection(ctx, arm, object_id, attempt)
    elif phase == "grasp":
        if type(candidate_id) is not int or candidate_id not in ctx.candidates:
            raise ValueError("请提供 generate_grasp_pose 返回的有效 candidate_id")
        record = ctx.candidates[candidate_id]
        object_id = record["object_id"]
        if record["physics_steps"] != physics_steps(ctx):
            raise ValueError("生成抓姿后机械臂已移动，请重新观测、测量并生成抓姿")
        if requested_object is not None and requested_object != object_id:
            raise ValueError("抓姿与 object_id 不匹配")
        attempt.update(rank=candidate_id, object_id=object_id, crosswise_error_deg=record["angle_error"])
        if arm.arm_name not in record["ik_arms"]:
            choices = "、".join(record["ik_arms"]) or "请使用 generate_grasp_pose 已返回的候选"
            raise ValueError(f"抓姿 {candidate_id} 未通过 {arm.arm_name} 的双端点 IK 检查。可选：{choices}")
        candidate = record["candidate"]
        if "grip_width_mm" in candidate:
            attempt.update(grip_width_mm=round(candidate["grip_width_mm"], 1),
                           center_offset_mm=round(candidate["center_offset_mm"], 1))
            ctx.log(f"检查抓姿 {candidate_id}：预计夹持宽 {attempt['grip_width_mm']} mm，"
                    f"距可见轮廓中心 {attempt['center_offset_mm']} mm")
        target = get_target(ctx, object_id)
        current = bottle_pose(layout, target["target_label"])
        _check_target_pose(target, current)
        task_env.render()
        goals = [("pregrasp", candidate["pregrasp_pose"]), ("approach", candidate["grasp_pose"])]
        paths = _plan_open_paths(ctx, arm, goals, attempt, target["target_label"])
    elif phase == "lift":
        if (ctx.grasp_arm != arm.arm_name
                or not np.isclose(aperture, GRIPPER_CLOSED_M, rtol=0, atol=1e-6)):
            raise ValueError("抬升规划需要当前机械臂已在抓姿位置闭爪")
        held_candidate_id = ctx.last_grasp.candidate_id
        if candidate_id is not None and candidate_id != held_candidate_id:
            raise ValueError(f"抬升计划使用当前已闭爪的候选 {held_candidate_id}")
        candidate_id = held_candidate_id
        object_id = ctx.grasp_object_id
        if requested_object is not None and requested_object != object_id:
            raise ValueError("夹持对象与 object_id 不匹配")
        target = get_target(ctx, object_id)
        label = target["target_label"]
        current = bottle_pose(layout, label)
        rise = ctx.lift_height_m
        if ctx.last_grasp.lifts_executed:
            rise = ctx.last_grasp.extra_rise_m
            if (rise is None or ctx.last_grasp.steps != physics_steps(ctx)
                    or ctx.last_grasp.lifts_executed != 1):
                raise ValueError("该次夹持已执行过抬升，当前状态不适合继续抬升，请重新评估抓取")
            attempt["corrective_lift"] = True
        vertices = np.asarray(target["vertices"], dtype=float)
        if vertices.ndim != 2 or vertices.shape[1] != 3 or len(vertices) < 4 or not np.isfinite(vertices).all():
            raise ValueError("目标缺少可用的碰撞网格")
        arm_root = _arm_root(task_env, arm)
        fingers = {link: f"{arm_root}/{link}" for link in arm.gripper_finger_links}
        paths, lift_offset = _plan_pickup_lift(ctx, arm, (ctx.roots, label, fingers),
                                               vertices, current, aperture, attempt, rise)
    else:
        raise ValueError(f"未知规划阶段 {phase!r}")

    plan_id = f"plan_{len(ctx.plans) + 1}"
    ctx.plans[plan_id] = MotionPlan(arm.arm_name, object_id, candidate_id, paths,
                                    physics_steps(ctx), current)
    attempt.pop("stage", None)
    attempt.update(status="success", plan_id=plan_id)
    result = {"plan_id": plan_id, "phase": phase, "arm": arm.arm_name, "candidate_id": candidate_id,
              "object_id": object_id, "segments": list(paths)}
    if phase == "inspect":
        result.pop("candidate_id")
        result["camera"] = attempt["camera"]
    elif phase == "lift":
        result["planned_rise_m"] = lift_offset[2]
        result["planned_offset_world_m"] = lift_offset
    return result

