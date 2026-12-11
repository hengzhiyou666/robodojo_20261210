"""Segment a requested object in the active calibrated observation."""

import json

from PIL import Image, ImageDraw

from .observe import current_observation


def save_detection_image(image_path, objects, output_path):
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    draw = ImageDraw.Draw(image)
    palette = ("#26c5e8", "#ffb64d", "#bc92ff", "#39e792")
    for index, item in enumerate(objects):
        box = tuple(item["box_xyxy"])
        color = palette[index % len(palette)]
        draw.rectangle(box, outline=color, width=2)
        draw.text(
            (box[0] + 2, max(0, box[1] - 14)), item["id"],
            fill=color, stroke_width=2, stroke_fill="black",
        )
    image.save(output_path)


def find_object(ctx, observation_id, name, color=None):
    observation = current_observation(ctx)
    if observation["id"] != observation_id:
        raise ValueError("请先调用 observe 并使用最新的 observation_id")

    directory = observation["directory"]
    output_dir = directory / f"find_{len(list(directory.glob('find_*'))) + 1}"
    output_dir.mkdir()
    segmentation = ctx.model.find(observation["image"], name, color, output_dir)

    detections = {}
    objects = []
    for index, item in enumerate(segmentation["objects"], start=len(ctx.detections) + 1):
        object_id = f"obj_{index}"
        sam_id = item["id"]
        mask_path = output_dir / f"mask_{sam_id}.png"
        if not mask_path.is_file():
            raise FileNotFoundError(f"SAM3 未保存掩码 {mask_path.name}")
        public = {"id": object_id, "box_xyxy": item["box_xyxy"], "score": item["score"]}
        objects.append(public)
        detections[object_id] = {
            **public,
            "observation_id": observation_id,
            "mask": mask_path,
            "sam_id": sam_id,
            "camera": segmentation["camera"],
            "sam3_prompt": segmentation["sam3_prompt"],
        }

    result = {"observation_id": observation_id, "count": len(objects), "objects": objects}
    (output_dir / "detections.json").write_text(
        json.dumps(
            {**result, "sam3_prompt": segmentation["sam3_prompt"], "objects": [
                {**item, "mask": item["mask"].name} for item in detections.values()
            ]},
            ensure_ascii=False, indent=2, allow_nan=False,
        ) + "\n",
        encoding="utf-8",
    )
    if objects:
        model_image = output_dir / "detections.png"
        save_detection_image(observation["image"], objects, model_image)
    else:
        model_image = observation["image"]
    ctx.detections.update(detections)
    observation["model_image"] = model_image
    ctx.log(f"find_object 结果：找到 {len(objects)} 个候选")
    return result
