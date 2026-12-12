"""Segment each synchronized view and associate instances in world coordinates."""

from copy import deepcopy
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


def _find_view(ctx, camera, view, name, color, directory, crop=None):
    directory.mkdir(parents=True, exist_ok=True)
    image_path = view["image"]
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if crop is not None:
        image_path = directory / "crop.png"
        image.crop(crop).save(image_path)
    result = ctx.model.find(image_path, name, color, directory, camera=camera)
    if result["camera"] != camera:
        raise ValueError(f"SAM3 返回的相机 {result['camera']} 与 {camera} 不匹配")
    items = []
    for item in result["objects"]:
        mask = directory / f"mask_{item['id']}.png"
        if not mask.is_file():
            raise FileNotFoundError(f"SAM3 未保存掩码 {mask.name}")
        box = item["box_xyxy"]
        if crop is not None:
            # Never use crop coordinates with the full camera calibration.
            with Image.open(mask) as source:
                patch = source.convert("L")
            x, y, right, bottom = crop
            if patch.size != (right - x, bottom - y):
                raise ValueError("SAM3 补检掩码尺寸与裁剪图不一致")
            bounds = patch.getbbox()
            if not bounds or (bounds[0] == 0 or bounds[1] == 0
                              or bounds[2] == patch.width or bounds[3] == patch.height):
                continue  # Avoid planning from a truncated object.
            full = Image.new("L", image.size)
            full.paste(patch, (x, y))
            box = list(full.getbbox())
            mask = directory / f"full_mask_{item['id']}.png"
            full.save(mask)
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
                      "score": item["score"], "box_xyxy": box,
                      "rgbd": view["rgbd"], "cloud": (points, colors)})
    return result["sam3_prompt"], items


def _retry_crops(ctx, camera, view, name, directory):
    """Give small objects more SAM3 input pixels, without changing the prompt."""
    with Image.open(view["image"]) as image:
        width, height = image.size
    # Two overlapping 60%-scale windows cover the central tabletop band.
    candidates = []
    for index, x in enumerate((0, width * 2 // 5)):
        crop = (x, height // 5, x + width * 3 // 5, height * 4 // 5)
        _, detected = _find_view(ctx, camera, view, name, None, directory / str(index), crop)
        candidates.extend(detected)
    # Keep the higher-scoring instance when both windows see the same object.
    masks, items = [], []
    for item in sorted(candidates, key=lambda c: -c["score"]):
        with Image.open(item["mask"]) as source:
            mask = np.asarray(source) > 0
        if any(2 * (mask & prior).sum() > min(mask.sum(), prior.sum()) for prior in masks):
            continue
        masks.append(mask)
        items.append(item)
    return items


def find_object(ctx, observation_id, name, color=None):
    observation = current_observation(ctx)
    if observation["id"] != observation_id:
        raise ValueError("请先调用 observe 并使用最新的 observation_id")

    # observe replaces this dictionary, and current_observation rejects stale frames.
    query = " ".join(f"{color or ''} {name}".split()).casefold()
    cache = observation.setdefault("find_cache", {})
    if query in cache:
        previous, observation["model_image"] = cache[query]
        result = deepcopy(previous)
        result["cached"] = True
        ctx.log(f"find_object · 复用 {observation_id} 的“{query}”检测结果，跳过 SAM3")
        if not result["count"]:
            misses = [q for q, (data, _) in cache.items() if not data["count"]]
            result["hint"] = ("No mask. Do not repeat these same image queries: "
                              + ", ".join(misses) + ". Try another category synonym or stop.")
        return result

    directory = observation["directory"]
    output_dir = directory / f"find_{len(list(directory.glob('find_*'))) + 1}"
    output_dir.mkdir()
    views = observation["views"]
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

    retry = not (color or unavailable or any(found.values()) or observation.get("crop_retry"))
    if retry:
        observation["crop_retry"] = True
        ctx.log("find_object · 全图未检出，分区放大补检一次")
        for camera, view in views.items():
            try:
                found[camera] = _retry_crops(ctx, camera, view, name, output_dir / "crops" / camera)
            except (RuntimeError, ValueError, FileNotFoundError) as exc:
                unavailable[f"{camera}_crops"] = str(exc)
                ctx.log(f"find_object 跳过 {camera} 补检 · {exc}")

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
    if retry:
        result["crop_retry"] = True
    if unavailable:
        result["unavailable"] = unavailable
    if objects:
        # If only a wrist saw the target, show its full-size image on the left.
        observation["model_image"] = preview(images, objects[0]["camera"], output_dir / "detections.png")
    else:
        observation["model_image"] = observation["preview"]
        result["hint"] = ("No usable mask. Try a shorter category or a synonym without color. "
                          "Do not repeat the same query on these images.")
    (output_dir / "detections.json").write_text(
        json.dumps({**result, "sam3_prompt": prompt, "masks": masks}, ensure_ascii=False,
                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    ctx.detections.update(detections)
    if not unavailable:
        cache[query] = deepcopy(result), observation["model_image"]
    counts = "，".join(f"{camera} {len(items)}" for camera, items in found.items())
    ctx.log(f"find_object · {counts} · 跨视角关联后 {len(objects)} 个候选")
    return result
