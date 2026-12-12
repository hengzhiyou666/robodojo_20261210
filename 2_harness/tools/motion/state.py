"""State shared by the planning, arm, and gripper tools."""

from dataclasses import dataclass

import numpy as np

from .playback import Playback


START_JOINT_TOLERANCE_RAD = 0.02
HOLD_STEPS = 50
GRIPPER_CLOSED_M = 0.0


@dataclass
class MotionPlan:
    arm: str
    object_id: str
    candidate_id: int | None
    paths: dict[str, tuple[np.ndarray, np.ndarray]]
    steps: int
    target_pose: np.ndarray | None
    completed: int = 0
    lifts_executed: int = 0
    extra_rise_m: float | None = None

    @property
    def pending(self):
        return list(self.paths)[self.completed:]


def physics_steps(ctx):
    return ctx.playback.steps if ctx.playback is not None else 0


def get_arm(ctx, name):
    if name not in ("left_arm", "right_arm"):
        raise ValueError(f"未知机械臂 {name!r}")
    return ctx.task_env.robot_manager.get_robot_by_arm_name(name)


def commanded_aperture(ctx, arm):
    if ctx.playback is not None:
        return ctx.playback.aperture(arm)
    manager = ctx.task_env.robot_manager
    grip_key = manager.process_name(arm.gripper_name)
    aperture = manager.control_manager.get_last_commanded_gripper(0, grip_key)
    return float(arm.gripper_scale[1] if aperture is None else aperture)


def get_playback(ctx):
    if ctx.playback is None:
        ctx.playback = Playback(ctx.task_env, ctx.run_dir)
    return ctx.playback


def get_target(ctx, object_id):
    measurement = ctx.measurements.get(object_id)
    if not measurement or "target_label" not in measurement:
        raise ValueError("该目标没有通过抓姿生成时的场景复核")
    return measurement


def check_joints(ctx, arm, expected):
    joints = np.asarray(ctx.task_env.robot_manager.get_joint(arm, env_idx_list=[0])[0])
    if (joints.shape != expected.shape or not np.isfinite(joints).all()
            or not np.allclose(joints, expected, rtol=0, atol=START_JOINT_TOLERANCE_RAD)):
        raise ValueError("机械臂当前位置与轨迹起点不一致，请重新调用 check_motion")


def mark_motion_started(ctx):
    ctx.passed = False
    ctx.report["passed"] = False

