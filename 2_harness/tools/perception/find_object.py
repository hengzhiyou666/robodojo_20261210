"""Segment each synchronized view and associate instances in world coordinates."""

import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from general_pickup_perception import measure_target
from .multiview import match_views
from .observe import current_observation, preview


def save_detection_image(image_path, objects, output_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=17)
    palette = ("#26c5e8", "#ffb64d", "#bc92ff", "#39e792")
    for item in objects:
        box = tuple(item["box_xyxy"])
        color = palette[(int(item["id"].split("_")[1]) - 1) % len(palette)]
        draw.rectangle(box, outline=color, width=2)
        draw.text((box[0], max(0, box[1] - 21)), item["id"], font=font, fill=color,
                  stroke_width=2, stroke_fill="black")
    image.save(output_path)


def _find_view(ctx, camera, view, name, color, directory):
    directory.mkdir(exist_ok=True)
    result = ctx.model.find(view["image"], name, color, directory, camera=camera)
    if result["camera"] != camera:
        raise ValueError(f"SAM3 返回的相机 {result['camera']} 与 {camera} 不匹配")
    items = []
    with Image.open(view["image"]) as source:
        image = source.convert("RGB")
    for item in result["objects"]:
        mask = directory / f"mask_{item['id']}.png"
        if not mask.is_file():
            raise FileNotFoundError(f"SAM3 未保存掩码 {mask.name}")
        # Project using this view's own depth and pose. Never compare box pixels across cameras.
        try:
            _, points, colors = measure_target(image, mask, view["rgbd"], item["id"])
        except (ValueError, np.linalg.LinAlgError) as exc:
            ctx.log(f"find_object 跳过 {camera} 掩码 {item['id']} · {exc}")
            continue
        if len(points) < 12:
            ctx.log(f"find_object 跳过 {camera} 掩码 {item['id']} · 有效点不足 12 个")
            continue
        items.append({"camera": camera, "sam_id": item["id"], "mask": mask,
                      "score": item["score"], "box_xyxy": item["box_xyxy"],
                      "rgbd": view["rgbd"], "cloud": (points, colors)})
    return result["sam3_prompt"], items


def find_object(ctx, observation_id, name, color=None, *, cameras=None):
    observation = current_observation(ctx)
    if observation["id"] != observation_id:
        raise ValueError("请先调用 observe 并使用最新的 observation_id")

    directory = observation["directory"]
    output_dir = directory / f"find_{len(list(directory.glob('find_*'))) + 1}"
    output_dir.mkdir()
    views = {k: v for k, v in observation["views"].items() if cameras is None or k in cameras}
    if not views:
        raise ValueError(f"所需视角 {cameras} 不可用，请重新观测")
    found, unavailable = {}, {}
    for camera, view in views.items():
        # Keep the existing head mask path for older single-view inspection scripts.
        folder = output_dir if camera == "head" else output_dir / camera
        try:
            prompt, found[camera] = _find_view(ctx, camera, view, name, color, folder)
        except (RuntimeError, ValueError, FileNotFoundError) as exc:
            unavailable[camera] = str(exc)
            ctx.log(f"find_object 跳过 {camera} · {exc}")
    if not found:
        raise ValueError(f"所有视角的分割均失败 · {unavailable}")

    groups = match_views({k: [item["cloud"][0] for item in v] for k, v in found.items()},
                         observation["camera"])
    labels = {camera: [] for camera in views}
    objects, detections, masks = [], {}, {}
    for index, group in enumerate(groups, start=len(ctx.detections) + 1):
        object_id = f"obj_{index}"
        sources = {camera: found[camera][i] for camera, i in group.items()}
        first = next(iter(sources.values()))
        public = {"id": object_id, "camera": first["camera"], "views": list(sources),
                  "box_xyxy": first["box_xyxy"], "score": first["score"]}
        objects.append(public)
        detections[object_id] = {**public, "observation_id": observation_id,
                                 "sam3_prompt": prompt, "sources": sources}
        masks[object_id] = {}
        for camera, item in sources.items():
            labels[camera].append({"id": object_id, "box_xyxy": item["box_xyxy"]})
            masks[object_id][camera] = {
                "mask": str(item["mask"].relative_to(output_dir)), "sam_id": item["sam_id"],
                "score": item["score"], "box_xyxy": item["box_xyxy"],
            }

    images = {}
    for camera, view in views.items():
        images[camera] = view["image"]
        if labels[camera]:
            images[camera] = output_dir / f"cam_{camera}_detections.png"
            save_detection_image(view["image"], labels[camera], images[camera])
    result = {"observation_id": observation_id, "count": len(objects), "objects": objects}
    if unavailable:
        result["unavailable"] = unavailable
    if objects:
        # If only a wrist saw the target, show its full-size image on the left.
        observation["model_image"] = preview(images, objects[0]["camera"], output_dir / "detections.png")
    else:
        observation["model_image"] = observation["preview"]
        result["hint"] = "No usable mask in these views. Try a shorter category or a synonym without a color."
    (output_dir / "detections.json").write_text(
        json.dumps({**result, "sam3_prompt": prompt, "masks": masks}, ensure_ascii=False,
                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    ctx.detections.update(detections)
    counts = "，".join(f"{camera} {len(items)}" for camera, items in found.items())
    ctx.log(f"find_object · {counts} · 跨视角关联后 {len(objects)} 个候选")
    return result
