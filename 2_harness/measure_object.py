"""Measure a detected object's visible surface from a RoboDojo head capture."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image


def measure_object(object_id: int, *, rgbd_path: Path, detection_dir: Path) -> dict:
    call = json.loads((detection_dir / "tool_call.json").read_text(encoding="utf-8"))
    detected_image = Path(call["image"]).resolve()
    capture_image = (rgbd_path.parent / "cam_head.png").resolve()
    if detected_image != capture_image:
        raise ValueError(f"掩码使用的 RGB 图与深度采集不匹配: {detected_image} vs {capture_image}")

    result = json.loads((detection_dir / "tool_result.json").read_text(encoding="utf-8"))
    object_ids = [obj["id"] for obj in result["objects"]]
    if result["camera"] != "head":
        raise ValueError("当前工具需要 cam_head 的检测结果")
    if object_id not in object_ids:
        raise ValueError(f"找不到物体 {object_id}，可用编号: {object_ids}")

    with Image.open(capture_image) as image:
        width, height = image.size
    with Image.open(detection_dir / f"mask_{object_id}.png") as image:
        mask = np.asarray(image.convert("L")) > 0
    with np.load(rgbd_path, allow_pickle=False) as capture:
        depth = capture["depth_m"]
        intrinsics = capture["intrinsic_matrix"].astype(np.float64)
        world_to_camera = capture["world_to_camera_optical"].astype(np.float64)

    if mask.shape != (height, width) or depth.shape != (height, width):
        raise ValueError(f"RGB、掩码和深度尺寸不一致: {(height, width)}, {mask.shape}, {depth.shape}")
    if intrinsics.shape != (3, 3) or world_to_camera.shape != (4, 4):
        raise ValueError("相机内参或外参尺寸异常")
    if not np.isfinite(intrinsics).all() or not np.isfinite(world_to_camera).all():
        raise ValueError("相机内参或外参含非有限值")
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    if fx <= 0 or not np.isclose(fx, fy):
        raise ValueError("需要方形像素校正后的 cam_head 内参，请选用校正后的 RGB-D 文件")

    rows, cols = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if not rows.size:
        raise ValueError(f"物体 {object_id} 的掩码里没有有效深度")

    # Isaac renders each depth sample at the center of its image pixel.
    pixels = np.stack((cols + 0.5, rows + 0.5, np.ones(rows.size)))
    points_camera = np.linalg.solve(intrinsics, pixels) * depth[rows, cols]
    camera_to_world = np.linalg.inv(world_to_camera)
    points_world = camera_to_world[:3, :3] @ points_camera + camera_to_world[:3, 3:4]
    return {
        "object_id": object_id,
        "frame": "world",
        "surface_median_xyz_m": np.median(points_world, axis=1).tolist(),
        "valid_points": rows.size,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rgbd", type=Path, required=True, help="同帧校正后的 RGB-D .npz 文件")
    parser.add_argument("--detections", type=Path, required=True, help="find_object 的输出目录")
    parser.add_argument("--object-id", type=int, required=True, help="检测返回的物体编号")
    args = parser.parse_args()
    try:
        result = measure_object(args.object_id, rgbd_path=args.rgbd, detection_dir=args.detections)
    except (OSError, ValueError, KeyError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"measure_object: {error}\n")
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
