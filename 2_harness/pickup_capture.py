"""Capture calibrated RoboDojo RGB-D and show the head camera in Isaac Sim."""

from pathlib import Path

import numpy as np
from PIL import Image


PICKUP_CAMERAS = ("head", "left_wrist", "right_wrist")


def _camera_by_name(task_env, env_idx, camera_name):
    manager = task_env.camera_manager
    try:
        camera_idx = manager.camera_names[env_idx].index(camera_name)
        return manager.cameras[env_idx][camera_idx]
    except (IndexError, ValueError) as error:
        raise ValueError(f"在仿真环境 {env_idx} 找不到相机 {camera_name}") from error


def set_pickup_view(task_env, env_idx=0, *, gui):
    """Select the live head camera, or frame the table with the perspective camera."""
    if not gui:
        return {"mode": "headless", "message": "无界面模式"}

    try:
        from omni.kit.viewport.utility import get_active_viewport

        viewport = get_active_viewport()
    except (ImportError, RuntimeError) as error:
        return {"mode": "unavailable", "message": "无法连接 Isaac Sim 视口", "detail": str(error)}
    if viewport is None:
        return {"mode": "unavailable", "message": "没有可用的 Isaac Sim 视口"}

    try:
        camera = _camera_by_name(task_env, env_idx, "cam_head")
        camera_path = camera.prim_path
        viewport.camera_path = camera_path
        if str(viewport.camera_path) != camera_path:
            raise RuntimeError(f"视口未接受相机 {camera_path}")
    except (AttributeError, IndexError, RuntimeError, ValueError) as error:
        head_error = str(error)
    else:
        report = {"mode": "cam_head", "message": "头部相机 cam_head", "camera_prim": camera_path}
        try:
            # Preserve the sensor's framing when the desktop viewport has a different aspect ratio.
            viewport.fill_frame = False
            viewport.resolution = camera.get_resolution()
            report["resolution"] = [int(value) for value in viewport.resolution]
        except (AttributeError, RuntimeError, TypeError, ValueError) as error:
            report["detail"] = str(error)
        return report

    try:
        from isaacsim.core.utils.viewports import set_camera_view

        table = task_env.scene_manager._tables[env_idx]
        center = np.asarray(table.get_world_pose()[0], dtype=float)
        dims = np.asarray(table.get_local_scale(), dtype=float)
        if center.shape != (3,) or dims.shape != (3,) or not np.isfinite([center, dims]).all() or (dims <= 0).any():
            raise ValueError("桌板坐标或尺寸无效")
        target = center + np.array([0., 0., dims[2] / 2])
        eye = target + max(dims[:2]) * np.array([0., -0.9, 0.85])
        perspective = "/OmniverseKit_Persp"
        set_camera_view(eye, target, camera_prim_path=perspective, viewport_api=viewport)
        viewport.camera_path = perspective
        if str(viewport.camera_path) != perspective:
            raise RuntimeError("视口未接受透视相机")
    except (AttributeError, ImportError, IndexError, RuntimeError, ValueError) as error:
        return {
            "mode": "unavailable", "message": "无法设置 Isaac Sim 视角",
            "detail": f"cam_head: {head_error}; tabletop: {error}",
        }
    return {
        "mode": "tabletop", "message": "桌面前上方视角", "camera_prim": perspective,
        "eye_world_m": eye.tolist(), "target_world_m": target.tolist(), "detail": head_error,
    }


def capture_camera_rgbd(task_env, obs, run_dir, camera):
    """Save the requested view and read its current optical transform."""
    if camera not in PICKUP_CAMERAS:
        raise ValueError(f"未知相机 {camera!r}，可用相机为 {', '.join(PICKUP_CAMERAS)}")
    camera_name = f"cam_{camera}"
    frame = obs["vision"].get(camera_name)
    if frame is None or "color" not in frame:
        raise ValueError(f"观测中缺少 {camera_name} 的 RGB 图像")
    if "depth" not in frame:
        raise ValueError(f"观测中缺少 {camera_name} 的深度图，请启用 distance_to_image_plane")
    rgb = np.asarray(frame["color"])
    depth = np.asarray(frame["depth"])
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != depth.shape:
        raise ValueError(f"{camera_name} 的 RGB 和深度尺寸不一致: {rgb.shape}, {depth.shape}")
    if not (np.isfinite(depth) & (depth > 0)).any():
        raise ValueError(f"{camera_name} 的深度图没有有效像素")

    sensor = _camera_by_name(task_env, obs["env_idx"], camera_name)
    intrinsics = np.array(sensor.get_intrinsics_matrix(device="cpu"), copy=True)
    # Isaac Sim recomputes world pose through the wrist mount for every call.
    world_to_camera = np.asarray(sensor.get_view_matrix_ros(device="cpu"))
    if intrinsics.shape != (3, 3) or world_to_camera.shape != (4, 4):
        raise ValueError(f"{camera_name} 的相机矩阵尺寸异常")
    if not np.isfinite(intrinsics).all() or not np.isfinite(world_to_camera).all() or intrinsics[0, 0] <= 0:
        raise ValueError(f"{camera_name} 的相机矩阵无效")

    # Kit fits the vertical aperture to the rendered aspect ratio, while the camera reports the authored aperture.
    intrinsics[1, 1] = intrinsics[0, 0]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(run_dir / f"{camera_name}.png")
    path = run_dir / f"{camera_name}_rgbd.npz"
    np.savez_compressed(
        path, depth_m=depth, intrinsic_matrix=intrinsics, world_to_camera_optical=world_to_camera,
    )
    return path


def capture_head_rgbd(task_env, obs, run_dir):
    return capture_camera_rgbd(task_env, obs, run_dir, "head")
