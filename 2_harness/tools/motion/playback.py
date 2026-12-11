"""Execute checked joint trajectories in one live RoboDojo episode."""

import time

import numpy as np

from replay_open_approach import head_frame


class Playback:
    def __init__(self, task_env, run_dir):
        from utils.save_file import VideoStreamWriter

        self.task_env = task_env
        self.manager = task_env.robot_manager
        self.steps = 0
        self.controls = {}
        for robot in self.manager.robot_list:
            arm_key = self.manager.process_name(robot.arm_name)
            grip_key = self.manager.process_name(robot.gripper_name)
            position = self._joint_position(robot)
            self.controls[arm_key] = {"position": position, "velocity": np.zeros_like(position)}
            aperture = self.manager.control_manager.get_last_commanded_gripper(0, grip_key)
            if aperture is None:
                aperture = float(robot.gripper_scale[1])
            self.controls[grip_key] = {"position": [aperture] * 2, "velocity": [0.0, 0.0]}

        self.video_path = run_dir / "cam_head.mp4"
        rgb = head_frame(task_env)
        self.video = VideoStreamWriter(str(self.video_path), *rgb.shape, fps=25)
        try:
            self.video.append(rgb)
        except Exception:
            self.video.abort()
            raise
        self.last_frame = time.monotonic()

    def _joint_position(self, arm):
        return self.manager.get_joint(arm, env_idx_list=[0])[0]

    def aperture(self, arm):
        grip_key = self.manager.process_name(arm.gripper_name)
        return self.controls[grip_key]["position"][0]

    def _push(self, arm, position, velocity, aperture):
        if not self.task_env.app.is_running():
            raise RuntimeError("仿真窗口已关闭")
        arm_key = self.manager.process_name(arm.arm_name)
        grip_key = self.manager.process_name(arm.gripper_name)
        self.controls[arm_key] = {"position": position, "velocity": velocity}
        self.controls[grip_key]["position"] = [aperture] * 2
        self.manager.control_manager.push([0], [[self.controls]])
        self.task_env.step(env_idx_list=[0], decimation=1)
        self.task_env.reward_manager.step(env_idx_list=[0])
        self.steps += 1
        actual = self._joint_position(arm)
        error = float(np.max(np.abs(actual - position)))
        if not np.isfinite(error) or error > 0.10:
            raise ValueError(f"{arm.arm_name} 关节跟踪超差，第 {self.steps} 步")

        if self.steps % 10 == 0:
            self.video.append(head_frame(self.task_env))
            time.sleep(max(0.0, 0.04 - (time.monotonic() - self.last_frame)))
            self.last_frame = time.monotonic()

    def move(self, arm, positions, velocities):
        aperture = self.aperture(arm)
        arm_key = self.manager.process_name(arm.arm_name)
        try:
            for position, velocity in zip(positions[1:], velocities[1:], strict=True):
                self._push(arm, position, velocity, aperture)
        finally:
            measured = self._joint_position(arm)
            self.controls[arm_key] = {"position": measured, "velocity": np.zeros_like(measured)}

    def set_grip(self, arm, aperture):
        if not np.isfinite(aperture) or not arm.gripper_scale[0] <= aperture <= arm.gripper_scale[1]:
            raise ValueError("夹爪开度超出 ARX X5 关节范围")
        current = self.aperture(arm)
        if np.isclose(current, aperture, atol=1e-6, rtol=0.0):
            return
        position = self._joint_position(arm)
        velocity = np.zeros_like(position)
        for command in np.linspace(current, aperture, 61)[1:]:
            for _ in range(4):
                self._push(arm, position, velocity, float(command))

    def hold(self, arm, position):
        self._push(arm, position, np.zeros_like(position), self.aperture(arm))

    def finish(self):
        self.video.close(announce=False)


def finalize_video(ctx):
    if ctx.playback is not None:
        ctx.report["physics_steps"] = ctx.playback.steps
        ctx.playback.finish()
        ctx.report["video"] = str(ctx.playback.video_path.resolve())
