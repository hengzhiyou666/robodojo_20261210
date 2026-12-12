"""Execute the one checked trajectory segment named in the tool request."""

import numpy as np
from scipy.spatial.transform import Rotation

from verify_sim_lift import bottle_pose
from tools.perception.observe import current_observation

from .state import (HOLD_STEPS, check_joints, commanded_aperture, get_arm, get_playback,
                    get_target, mark_motion_started, physics_steps)


_VIEW_SEGMENTS = {"inspect", "clear_view", "scan"}


def _verify_lift(ctx, arm, final_joint_position, target):
    task_env = ctx.task_env
    layout = task_env.scene_manager.layout_manager
    label = target["target_label"]
    starting_xyz = target["initial_target_pose"][:3, 3]
    hold_heights = []
    for _ in range(HOLD_STEPS):
        ctx.playback.hold(arm, final_joint_position)
        displacement = bottle_pose(layout, label)[:3, 3] - starting_xyz
        hold_heights.append(float(displacement[2]))

    robodojo_success = bool(task_env.is_episode_end() and task_env.success[0])
    minimum_rise = min(hold_heights)
    ctx.passed = robodojo_success and minimum_rise > ctx.required_lift_m
    metrics = {
        "target_rise_m": hold_heights[-1],
        "target_displacement_world_m": displacement.tolist(),
        "minimum_hold_rise_m": minimum_rise,
        "required_lift_m": ctx.required_lift_m,
        "robodojo_success": robodojo_success,
        "passed": ctx.passed,
    }
    ctx.report.update(metrics)
    ctx.log(
        f"RoboDojo 判分：{'成功' if robodojo_success else '未通过'}。"
        f"保持期间目标最低抬升 {minimum_rise * 1000:.1f} mm，"
        f"本地验收{'通过' if ctx.passed else '未通过'}"
    )
    return metrics


def move_arm(ctx, plan_id, segment):
    plan = ctx.plans.get(plan_id)
    if plan is None:
        raise ValueError(f"找不到计划 {plan_id}，请使用 check_motion 返回的 plan_id")
    pending = plan.pending
    if segment not in plan.paths:
        segments = "、".join(plan.paths)
        if segment in _VIEW_SEGMENTS or _VIEW_SEGMENTS.intersection(plan.paths):
            raise ValueError(f"计划 {plan_id} 只包含 {segments}，请为 {segment} 单独规划轨迹")
        status = "，且都已执行完毕" if not pending else ""
        phase = "lift" if segment == "lift" else "grasp"
        raise ValueError(
            f"计划 {plan_id} 只包含 {segments}{status}，无法执行 {segment}。"
            f"请调用 check_motion(phase=\"{phase}\", arm=\"{plan.arm}\") 生成新计划，"
            "再用返回的 plan_id 调用 move_arm"
        )
    if not pending:
        raise ValueError(f"计划 {plan_id} 的轨迹段已全部执行完毕。再次移动前请调用 check_motion 生成新计划")
    if pending[0] != segment:
        raise ValueError(f"计划 {plan_id} 当前应先执行 {pending[0]}，本次请求的是 {segment}")
    if plan.steps != physics_steps(ctx):
        raise ValueError(f"计划 {plan_id} 生成后仿真状态已变化，请重新调用 check_motion")

    arm = get_arm(ctx, plan.arm)
    positions, velocities = plan.paths[segment]
    check_joints(ctx, arm, positions[0])
    if segment in _VIEW_SEGMENTS:
        if segment != "inspect" and getattr(ctx, "strategy", None) != "guided":
            raise ValueError(f"{segment} 仅适用于 guided 策略")
        if plan.observation_id != current_observation(ctx)["id"]:
            raise ValueError("观察计划对应的观测已更换，请重新规划")
        if ctx.grasp_arm is not None or not np.isclose(
                commanded_aperture(ctx, arm), arm.gripper_scale[1], rtol=0, atol=1e-6):
            raise ValueError(f"观察动作要求 {plan.arm} 张爪且没有机械臂处于抓取状态")
    else:
        target = get_target(ctx, plan.object_id)
        live_pose = bottle_pose(ctx.task_env.scene_manager.layout_manager, target["target_label"])
        moved_m = np.linalg.norm(live_pose[:3, 3] - plan.target_pose[:3, 3])
        rotation = Rotation.from_matrix(plan.target_pose[:3, :3].T @ live_pose[:3, :3]).magnitude()
        if moved_m > 0.008 or rotation > np.deg2rad(5):
            raise ValueError("目标相对规划时已移动，请重新检查轨迹")

    playback = get_playback(ctx)
    mark_motion_started(ctx)
    if segment != "lift":
        ctx.last_grasp = None
    start_steps = playback.steps
    arms_used = ctx.report.setdefault("arms_used", [])
    if plan.arm not in arms_used:
        arms_used.append(plan.arm)
    playback.move(arm, positions, velocities)
    result = {"plan_id": plan_id, "segment": segment, "arm": plan.arm, "object_id": plan.object_id}
    if segment in ("clear_view", "scan"):
        camera = "head" if segment == "clear_view" else (
            "left_wrist" if plan.arm == "left_arm" else "right_wrist")
        result.pop("object_id")
        result.update(camera=camera, new_observation_required=True,
                      view_hint=f"Request a fresh observe with camera={camera} before continuing.")
        ctx.log(f"{plan.arm} 已到达{('避让' if segment == 'clear_view' else '搜索')}位，等待重新观测")
    elif segment == "inspect":
        wrist = "left_wrist" if plan.arm == "left_arm" else "right_wrist"
        result.update(camera=wrist, new_observation_required=True,
                      view_hint=f"Request observe with camera={wrist} and locate the target in the new views.")
        ctx.log(f"腕部补看 · {wrist} 已到达观察位，等待重新观测")
    elif segment == "lift":
        result.update(_verify_lift(ctx, arm, positions[-1], target))
    elif segment == "pregrasp":
        batch = target["grasp_batch"]
        if (getattr(ctx, "strategy", None) != "guided" and batch["shape"] == "tall"
                and len(batch["views"]) == 1):
            wrist = "left_wrist" if plan.arm == "left_arm" else "right_wrist"
            result["view_hint"] = (
                f"The tall object's grasp used only {batch['views'][0]}. "
                f"You may now observe {wrist} to inspect the middle before approach. "
                "If you change the grasp, re-detect, measure and plan from the new observation."
            )
    elif segment == "approach":
        ctx.last_grasp = plan
        ctx.report.update(arm=plan.arm, candidate_rank=plan.candidate_id)
        result["at_grasp_pose"] = True
    plan.completed += 1
    plan.steps = physics_steps(ctx)
    result.update(physics_steps=plan.steps - start_steps, remaining_segments=plan.pending)
    return result

