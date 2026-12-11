"""Capture a calibrated RoboDojo head-camera frame."""

from pickup_capture import capture_head_rgbd


def _physics_steps(ctx):
    return ctx.playback.steps if ctx.playback is not None else 0


def current_observation(ctx):
    observation = ctx.observation
    if observation is None:
        raise ValueError("请先调用 observe 获取头部相机图像")
    if observation["physics_steps"] != _physics_steps(ctx):
        raise ValueError("仿真已推进，请重新调用 observe 获取当前图像")
    return observation


def observe(ctx, camera):
    if camera != "head":
        raise ValueError("当前可用相机为 head")

    frame = ctx.task_env.get_obs()
    observation_root = ctx.run_dir / "observations"
    observation_root.mkdir(exist_ok=True)
    observation_id = f"obs_{len(list(observation_root.glob('obs_*'))) + 1}"
    directory = observation_root / observation_id
    directory.mkdir()
    rgbd = capture_head_rgbd(ctx.task_env, frame, directory)
    image = directory / "cam_head.png"
    height, width = frame["vision"]["cam_head"]["color"].shape[:2]
    ctx.observation = {
        "id": observation_id,
        "directory": directory,
        "image": image,
        "model_image": image,
        "rgbd": rgbd,
        "physics_steps": _physics_steps(ctx),
    }
    return {"observation_id": observation_id, "camera": camera, "width": width, "height": height}
