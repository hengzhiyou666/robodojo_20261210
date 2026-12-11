"""Capture RoboDojo head RGB-D and show its camera in the Isaac Sim viewport."""

from pathlib import Path

import numpy as np
from PIL import Image


def _head_camera(task_env, env_idx):
    manager = task_env.camera_manager
    camera_idx = manager.camera_names[env_idx].index("cam_head")
    return manager.cameras[env_idx][camera_idx]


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
        camera = _head_camera(task_env, env_idx)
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


def capture_head_rgbd(task_env, obs, run_dir):
    frame = obs["vision"]["cam_head"]
    rgb = np.asarray(frame["color"])
    depth = np.asarray(frame["depth"])
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != depth.shape:
        raise ValueError(f"RGB 和深度尺寸不一致: {rgb.shape}, {depth.shape}")
    if not (np.isfinite(depth) & (depth > 0)).any():
        raise ValueError("深度图没有有效像素")

    camera = _head_camera(task_env, obs["env_idx"])
    intrinsics = np.array(camera.get_intrinsics_matrix(device="cpu"), copy=True)
    world_to_camera = np.asarray(camera.get_view_matrix_ros(device="cpu"))
    if intrinsics.shape != (3, 3) or world_to_camera.shape != (4, 4):
        raise ValueError("相机矩阵尺寸异常")
    if not np.isfinite(intrinsics).all() or not np.isfinite(world_to_camera).all() or intrinsics[0, 0] <= 0:
        raise ValueError("相机矩阵无效")

    # Kit fits the vertical aperture to the rendered aspect ratio, while the camera reports the authored aperture.
    intrinsics[1, 1] = intrinsics[0, 0]
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(run_dir / "cam_head.png")
    path = run_dir / "cam_head_rgbd.npz"
    np.savez_compressed(
        path, depth_m=depth, intrinsic_matrix=intrinsics, world_to_camera_optical=world_to_camera,
    )
    return path
