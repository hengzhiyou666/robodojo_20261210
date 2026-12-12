"""Move one requested jaw pair while holding the current arm pose."""

import numpy as np
from scipy.spatial.transform import Rotation

from verify_sim_lift import bottle_pose

from tools.motion.state import (GRIPPER_CLOSED_M, check_joints, commanded_aperture,
                                get_arm, get_playback, get_target, mark_motion_started, physics_steps)


def control_gripper(ctx, arm, command):
    robot = get_arm(ctx, arm)
    if command not in ("open", "close"):
        raise ValueError(f"未知夹爪命令 {command!r}")
    aperture = float(robot.gripper_scale[1]) if command == "open" else GRIPPER_CLOSED_M
    result = {"arm": arm, "command": command, "commanded_aperture_m": aperture}

    if command == "open":
        if not np.isclose(commanded_aperture(ctx, robot), aperture, rtol=0, atol=1e-6):
            playback = get_playback(ctx)
            mark_motion_started(ctx)
            if ctx.grasp_arm == arm:
                ctx.last_grasp = None
                ctx.grasp_arm = None
                ctx.grasp_object_id = None
            playback.set_grip(robot, aperture)
        return result

    plan = ctx.last_grasp
    if (plan is None or plan.arm != arm or plan.pending or "approach" not in plan.paths
            or plan.steps != physics_steps(ctx) or ctx.grasp_arm is not None):
        raise ValueError("闭爪需要该机械臂刚执行完通过检查的抓取接近段")
    check_joints(ctx, robot, plan.paths["approach"][0][-1])
    label = get_target(ctx, plan.object_id)["target_label"]
    layout = ctx.task_env.scene_manager.layout_manager
    initial = bottle_pose(layout, label)

    playback = get_playback(ctx)
    mark_motion_started(ctx)
    ctx.last_grasp = None
    playback.set_grip(robot, aperture)
    ctx.last_grasp = plan
    ctx.grasp_arm = arm
    ctx.grasp_object_id = plan.object_id
    current = bottle_pose(layout, label)
    displacement = current[:3, 3] - initial[:3, 3]
    rotation = np.degrees(Rotation.from_matrix(initial[:3, :3].T @ current[:3, :3]).magnitude())
    manager = ctx.task_env.robot_manager
    joint_positions = manager.get_end_effector_real_val(robot, env_idx_list=[0])[0].tolist()
    ctx.report.update(target_pose_after_close_world=current.tolist(),
                      target_translation_after_close_m=displacement.tolist(),
                      target_rotation_after_close_deg=float(rotation),
                      gripper_joint_positions_after_close_m=joint_positions)
    horizontal = float(np.linalg.norm(displacement[:2]))
    ctx.log(f"闭爪复核：目标横向位移 {horizontal * 1000:.1f} mm，旋转 {rotation:.1f}°")
    return {**result, "object_id": plan.object_id, "closed_at_grasp": True,
            "candidate_id": plan.candidate_id,
            "hint": f"Jaws closed. Lifting requires a new check_motion phase=lift for {arm}. "
                    "Opening releases the object. Holding is verified during lift.",
            "target_horizontal_displacement_m": horizontal, "target_rotation_deg": float(rotation)}

