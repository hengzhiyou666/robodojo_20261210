"""Fuse associated RGB-D mask samples for the object requested by Qwen."""

import json

import numpy as np

from .multiview import fuse_clouds
from .observe import current_observation


def _view_advice(observation, result, points):
    low, high = np.quantile(points, [0.025, 0.975], axis=0)
    height = high[2] - low[2]
    if height < 0.05 or height < 0.5 * min(high[:2] - low[:2]):
        return
    # Estimate vertical extent without letting a densely sampled top dominate.
    bottom, top = np.quantile(points[:, 2], [0.005, 0.995])
    middle = (top + bottom) / 2
    half_band = (top - bottom) * 0.05
    result["middle_band_z_m"] = [float(middle - half_band), float(middle + half_band)]
    result["middle_band_points"] = int(np.sum(np.abs(points[:, 2] - middle) <= half_band))
    if len(result["views"]) != 1:
        return
    arms = {"left_wrist": "left_arm", "right_wrist": "right_arm"}
    available = [arms[k] for k in observation["views"] if k in arms]
    if available:
        result["inspection_arms"] = available
        result["view_hint"] = (
            "Tall object seen from only one view. Consider check_motion phase=inspect with object_id "
            "and one arm to get a side view before grasp selection. Re-observing without moving "
            "cannot change the viewing angle."
        )


def save_cloud(path, detection, sources):
    points, colors = fuse_clouds([item["cloud"] for item in sources.values()])
    path.write_text(json.dumps({
        "frame": "world", "object_id": detection["id"], "camera": next(iter(sources)),
        "views": list(sources), "sam3_prompt": detection["sam3_prompt"],
        "pc": points.tolist(), "pc_color": np.rint(colors).astype(np.uint8).tolist(),
    }, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")
    return points


def measure_object(ctx, object_id):
    observation = current_observation(ctx)
    detection = ctx.detections.get(object_id)
    if detection is None or detection["observation_id"] != observation["id"]:
        raise ValueError("请使用当前观测中 find_object 返回的物体编号")

    if object_id not in ctx.measurements:
        directory = observation["directory"] / "measurements" / object_id
        directory.mkdir(parents=True, exist_ok=True)
        cloud_path = directory / "target_cloud.json"
        sources = detection["sources"]
        points = save_cloud(cloud_path, detection, sources)
        result = {
            "object_id": object_id, "frame": "world", "views": list(sources),
            "surface_median_xyz_m": np.median(points, axis=0).tolist(), "valid_points": len(points),
        }
        _view_advice(observation, result, points)
        ctx.measurements[object_id] = {
            "result": result, "cloud_path": cloud_path, "observation_dir": observation["directory"],
            "observation_id": observation["id"],
        }
    result = ctx.measurements[object_id]["result"]
    if "middle_band_points" in result:
        bottom, top = result["middle_band_z_m"]
        ctx.log(f"measure_object · 可见高度中间 10%（世界系 z {bottom:.3f}–{top:.3f} m）"
                f"采到 {result['middle_band_points']} 个点")
    xyz = ", ".join(f"{value:.4f}" for value in result["surface_median_xyz_m"])
    ctx.log(f"measure_object · {', '.join(result['views'])} · 世界坐标 ({xyz}) m，有效点 {result['valid_points']} 个")
    return result
