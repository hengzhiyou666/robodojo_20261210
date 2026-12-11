"""Project a selected SAM3 mask into RoboDojo world coordinates."""

import json

from PIL import Image

from general_pickup_perception import measure_target

from .observe import current_observation


def _measure_mask(ctx, observation, detection, object_id):
    with Image.open(observation["image"]) as source:
        result, points, colors = measure_target(
            source.convert("RGB"), detection["mask"], observation["rgbd"], object_id,
        )

    directory = observation["directory"] / "measurements" / object_id
    directory.mkdir(parents=True, exist_ok=True)
    cloud_path = directory / "target_cloud.json"
    cloud_path.write_text(
        json.dumps(
            {
                "frame": result["frame"],
                "object_id": object_id,
                "camera": detection["camera"],
                "sam3_prompt": detection["sam3_prompt"],
                "pc": points.tolist(),
                "pc_color": colors.tolist(),
            },
            ensure_ascii=False, allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    ctx.measurements[object_id] = {
        **result,
        "cloud_path": cloud_path,
        "observation_dir": observation["directory"],
        "rgbd_path": observation["rgbd"],
        "observation_id": observation["id"],
    }
    return result


def measure_object(ctx, object_id):
    observation = current_observation(ctx)
    detection = ctx.detections.get(object_id)
    if detection is None or detection["observation_id"] != observation["id"]:
        raise ValueError("请使用当前观测中 find_object 返回的物体编号")

    if measurement := ctx.measurements.get(object_id):
        result = {key: measurement[key] for key in ("object_id", "frame", "surface_median_xyz_m", "valid_points")}
    else:
        result = _measure_mask(ctx, observation, detection, object_id)
    xyz = ", ".join(f"{value:.4f}" for value in result["surface_median_xyz_m"])
    ctx.log(f"measure_object 结果：世界坐标 ({xyz}) m，有效点 {result['valid_points']} 个")
    return result
