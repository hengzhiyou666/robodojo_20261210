"""Execute the one checked trajectory segment named in the tool request."""

import numpy as np
from scipy.spatial.transform import Rotation

from verify_sim_lift import bottle_pose
from tools.perception.observe import current_observation

from .state import (HOLD_STEPS, check_joints, get_arm, get_playback, get_target,
                    mark_motion_started, physics_steps)


def _extra_rise(heights, required, nominal, count):
    """One small correction for a near miss that remained elevated throughout the hold."""
    low, high = min(heights), max(heights)
    if (count == 1 and required - 0.025 <= low <= required and high - low <= 0.005
            and 0 < nominal - heights[-1] <= 0.040):
        return nominal - heights[-1]
    return None


def _verify_lift(ctx, arm, final_joint_position, target):
    task_env = ctx.task_env
    layout = task_env.scene_manager.layout_manager
    label = target["target_label"]
    starting_xyz = np.asarray(ctx.report["target_start_world_m"])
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
    grasp = ctx.last_grasp
    grasp.steps = physics_steps(ctx)
    if not ctx.passed:
        grasp.extra_rise_m = _extra_rise(hold_heights, ctx.required_lift_m, ctx.lift_height_m,
                                          grasp.lifts_executed)
        if grasp.extra_rise_m is not None:
            metrics.update(extra_rise_m=grasp.extra_rise_m,
                           hint=f"Target just below goal. Keep jaws closed. A new check_motion phase=lift "
                                f"for {grasp.arm} can check one short correction.")
            ctx.log(f"保持高度略低，可重新规划补抬 {grasp.extra_rise_m * 1000:.1f} mm")
        elif minimum_rise < 0.01:
            metrics["hint"] = ("Target did not stay raised. Do not lift an empty gripper again. "
                               "Consider opening, reobserving and choosing a different grasp.")
        else:
            metrics["hint"] = "Hold or scoring failed. Reassess the grasp. No further lift on this grasp."
    ctx.report.setdefault("lift_history", []).append(dict(metrics))
    ctx.report.update({k: v for k, v in metrics.items() if k not in ("hint", "extra_rise_m")})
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
        if segment == "inspect" or "inspect" in plan.paths:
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
    if segment == "inspect":
        if ctx.measurements[plan.object_id]["observation_id"] != current_observation(ctx)["id"]:
            raise ValueError("补看计划对应的观测已更换，请重新规划")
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
    else:
        if ctx.last_grasp is None or ctx.grasp_arm != plan.arm or ctx.grasp_object_id != plan.object_id:
            raise ValueError("抬升计划与当前夹持状态不匹配")
        ctx.last_grasp.lifts_executed += 1
        ctx.last_grasp.extra_rise_m = None
    start_steps = playback.steps
    arms_used = ctx.report.setdefault("arms_used", [])
    if plan.arm not in arms_used:
        arms_used.append(plan.arm)
    playback.move(arm, positions, velocities)
    result = {"plan_id": plan_id, "segment": segment, "arm": plan.arm, "object_id": plan.object_id}
    if segment == "inspect":
        wrist = "left_wrist" if plan.arm == "left_arm" else "right_wrist"
        result.update(camera=wrist, new_observation_required=True,
                      view_hint=f"Request observe with camera={wrist} and locate the target in the new views.")
        ctx.log(f"腕部补看 · {wrist} 已到达观察位，等待重新观测")
    elif segment == "lift":
        result.update(_verify_lift(ctx, arm, positions[-1], target))
    elif segment == "pregrasp":
        result["hint"] = f"Pregrasp reached. The checked approach remains available on {plan_id}."
    elif segment == "approach":
        ctx.last_grasp = plan
        ctx.report.update(arm=plan.arm, candidate_rank=plan.candidate_id)
        result["at_grasp_pose"] = True
    plan.completed += 1
    plan.steps = physics_steps(ctx)
    result.update(physics_steps=plan.steps - start_steps, remaining_segments=plan.pending)
    return result

