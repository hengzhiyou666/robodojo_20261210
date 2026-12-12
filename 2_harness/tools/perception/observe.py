"""Capture the three X5 RGB-D views at one physics step."""

from PIL import Image, ImageDraw, ImageFont

from pickup_capture import PICKUP_CAMERAS, capture_camera_rgbd


def _physics_steps(ctx):
    return ctx.playback.steps if ctx.playback is not None else 0


def current_observation(ctx):
    observation = ctx.observation
    if observation is None:
        raise ValueError("请先调用 observe 获取当前相机图像")
    if observation["physics_steps"] != _physics_steps(ctx):
        raise ValueError("仿真已推进，请重新调用 observe 获取当前图像")
    return observation


def preview(images, primary, output):
    """A single compact Qwen input. All masks and boxes use the original pixel grids."""
    if len(images) == 1:
        return images[primary]
    order = [primary, *(name for name in images if name != primary)]
    canvas = Image.new("RGB", (960, 480), "#161c25")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=16)
    for idx, name in enumerate(order):
        x, y, width, height = (0, 0, 640, 480) if idx == 0 else (640, 240 * (idx - 1), 320, 240)
        with Image.open(images[name]) as source:
            image = source.convert("RGB")
        image.thumbnail((width, height), Image.Resampling.LANCZOS)
        canvas.paste(image, (x, y))
        draw.text((x+5, y+4), name, fill="white", font=font, stroke_width=2, stroke_fill="black")
    canvas.save(output)
    return output


def observe(ctx, camera):
    if camera not in PICKUP_CAMERAS:
        raise ValueError(f"可用相机为 {', '.join(PICKUP_CAMERAS)}")

    previous = ctx.observation
    if (previous and previous["physics_steps"] == _physics_steps(ctx)
            and previous["camera"] == camera and "capture" in previous
            and "unavailable" not in previous["capture"]):
        previous["model_image"] = previous["preview"]
        ctx.log(f"observe · 物理步未变化，复用 {previous['id']} 的同步画面")
        return {**previous["capture"], "cached": True,
                "hint": "Identical view. No physics step has elapsed. Repeating observe will not change the scene."}

    # get_obs also synchronizes the rendered frame. Never advance it between cameras.
    frame = ctx.task_env.get_obs()
    observation_root = ctx.run_dir / "observations"
    observation_root.mkdir(exist_ok=True)
    observation_id = f"obs_{len(list(observation_root.glob('obs_*'))) + 1}"
    directory = observation_root / observation_id
    directory.mkdir()
    views = {}
    errors = {}
    for name in PICKUP_CAMERAS:
        try:
            rgbd = capture_camera_rgbd(ctx.task_env, frame, directory, name)
        except (ValueError, KeyError, RuntimeError) as exc:
            errors[name] = str(exc)
            ctx.log(f"observe 跳过 {name} · {exc}")
            continue
        views[name] = {"image": directory / f"cam_{name}.png", "rgbd": rgbd}
    if not views:
        raise ValueError(f"所有相机均无可用 RGB-D 观测 · {errors}")
    primary = camera if camera in views else next(iter(views))
    image = preview({k: v["image"] for k, v in views.items()}, primary, directory / "views.png")
    height, width = frame["vision"][f"cam_{primary}"]["color"].shape[:2]
    ctx.observation = {
        "id": observation_id,
        "directory": directory,
        "camera": primary,
        "views": views,
        "model_image": image,
        "preview": image,
        "physics_steps": _physics_steps(ctx),
    }
    ctx.log(f"observe 获取 {len(views)} 路 RGB-D · {', '.join(views)} · 主视角 {primary}")
    result = {"observation_id": observation_id, "camera": primary, "views": list(views),
              "width": width, "height": height}
    if errors:
        result["unavailable"] = errors
    ctx.observation["capture"] = result.copy()
    return result
