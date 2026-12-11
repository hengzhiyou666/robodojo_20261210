"""Find and measure the instructed object in a saved General Pickup scene."""

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def log_reply_number(turn):
    print(f"[pickup] ──────── Qwen 第 {turn} 次回复 ────────", flush=True)


def measure_target(image, mask_path, rgbd_path, object_id):
    """Project the selected mask into world coordinates and keep its RGB colors."""
    with Image.open(mask_path) as mask_image:
        mask = np.asarray(mask_image.convert("L")) > 0
    with np.load(rgbd_path, allow_pickle=False) as capture:
        depth = capture["depth_m"]
        intrinsics = capture["intrinsic_matrix"].astype(np.float64)
        world_to_camera = capture["world_to_camera_optical"].astype(np.float64)

    rgb = np.asarray(image)
    if mask.shape != rgb.shape[:2] or depth.shape != mask.shape:
        raise ValueError(f"RGB、掩码和深度尺寸不一致: {rgb.shape}, {mask.shape}, {depth.shape}")
    if intrinsics.shape != (3, 3) or world_to_camera.shape != (4, 4):
        raise ValueError("相机内参或外参尺寸异常")
    if not np.isfinite(intrinsics).all() or not np.isfinite(world_to_camera).all():
        raise ValueError("相机内参或外参含非有限值")
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    if fx <= 0 or not np.isclose(fx, fy):
        raise ValueError("需要方形像素校正后的 cam_head 内参")

    rows, cols = np.nonzero(mask & np.isfinite(depth) & (depth > 0))
    if not rows.size:
        raise ValueError(f"物体 {object_id} 的掩码里没有有效深度")

    # Isaac reports optical-axis depth at pixel centers.
    pixels = np.stack((cols + 0.5, rows + 0.5, np.ones(rows.size)))
    points_camera = np.linalg.solve(intrinsics, pixels) * depth[rows, cols]
    camera_to_world = np.linalg.inv(world_to_camera)
    points_world = (camera_to_world[:3, :3] @ points_camera + camera_to_world[:3, 3:4]).T
    if not np.isfinite(points_world).all():
        raise ValueError("计算出的世界坐标含非有限值")
    return {
        "object_id": object_id,
        "frame": "world",
        "surface_median_xyz_m": np.median(points_world, axis=0).tolist(),
        "valid_points": rows.size,
    }, points_world, rgb[rows, cols]


def selected_object_id(call, detections):
    arguments = call.get("arguments")
    if (
        set(call) != {"tool", "arguments"} or call["tool"] != "measure_object"
        or not isinstance(arguments, dict) or set(arguments) != {"object_id"}
        or type(arguments["object_id"]) is not int
    ):
        raise ValueError("测量阶段需要 measure_object 请求和整数 object_id")
    object_id = arguments["object_id"]
    if object_id not in {obj["id"] for obj in detections}:
        raise ValueError(f"Qwen 请求测量的物体编号 {object_id} 不在检测结果中")
    return object_id


def run(run_dir):
    import torch
    from find_object_demo import (
        ROOT,
        AutoModelForImageTextToText,
        AutoProcessor,
        find_object,
        generate,
        parse_object,
        validate_find_object,
        write_json,
    )

    run_dir = run_dir.resolve()
    instruction = (run_dir / "instruction.txt").read_text(encoding="utf-8").strip()
    if not instruction:
        raise ValueError("instruction.txt 为空")
    rgbd_path = run_dir / "cam_head_rgbd.npz"
    if not rgbd_path.is_file():
        raise FileNotFoundError(rgbd_path)
    image_path = run_dir / "cam_head.png"
    with Image.open(image_path) as source:
        image = source.convert("RGB")
    if not torch.cuda.is_available():
        raise RuntimeError("当前进程无法访问 CUDA")

    print(f"[pickup] Qwen 读取任务：{instruction}", flush=True)
    checkpoint = ROOT / "1_models" / "Qwen3.5-4B"
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    raw = generate(model, processor, [
        {"role": "system", "content": (
            "Extract the object the user's instruction asks the robot to pick up. "
            'Return only JSON: {"tool":"find_object","arguments":'
            '{"camera":"head","name":"object category in English","color":null}}. '
            "Replace the name with the actual object category in lowercase English. "
            "Set color to a lowercase English color only if the user named one. "
            "Use null when the user did not specify a color. Omit height and action words."
        )},
        {"role": "user", "content": instruction},
    ])
    log_reply_number(1)
    call = parse_object(raw)
    validate_find_object(call)
    query = " ".join(part for part in (call["arguments"]["color"], call["arguments"]["name"]) if part)
    print(f"[pickup] Qwen 选中工具：find_object：查找 {query}", flush=True)
    write_json(run_dir / "tool_call.json", {
        "image": str(image_path.resolve()), "instruction": instruction, "raw": raw, "call": call,
    })
    print("[pickup] Harness 调用 find_object", flush=True)
    result = find_object(image, call["arguments"], run_dir)
    write_json(run_dir / "tool_result.json", result)
    detections = result["objects"]
    if not detections:
        raise ValueError("find_object 没有找到可测量的物体")
    print(f"[pickup] find_object：执行成功，找到 {result['count']} 个候选", flush=True)

    selection_text = f"Task: {instruction}\nDetections: {json.dumps(detections, ensure_ascii=False)}"
    marked_image = None
    user_content = selection_text
    if len(detections) > 1:
        marked_image = image.copy()
        draw = ImageDraw.Draw(marked_image)
        for item in detections:
            box = tuple(item["box_xyxy"])
            draw.rectangle(box, outline="orange", width=2)
            draw.text(box[:2], str(item["id"]), fill="white", stroke_width=2, stroke_fill="black")
        marked_image.save(run_dir / "detections.png")
        user_content = [{"type": "image"}, {"type": "text", "text": selection_text}]
    raw = generate(model, processor, [
        {"role": "system", "content": (
            "Choose the detected object that best matches the task. "
            "When equally suitable, pick the highest-scoring candidate. "
            'Return only JSON: {"tool":"measure_object","arguments":{"object_id":ID}}. '
            "Replace ID with an integer id from the detections."
        )},
        {"role": "user", "content": user_content},
    ], image=marked_image)
    log_reply_number(2)
    call = parse_object(raw)
    object_id = selected_object_id(call, detections)
    print(f"[pickup] Qwen 选中工具：measure_object：测量编号 {object_id}", flush=True)
    write_json(run_dir / "measure_call.json", {"raw": raw, "call": call})
    print(f"[pickup] Harness 调用 measure_object，候选 {object_id}", flush=True)
    measurement, points, colors = measure_target(
        image, run_dir / f"mask_{object_id}.png", rgbd_path, object_id,
    )
    write_json(run_dir / "measure_result.json", measurement)
    write_json(run_dir / "target_cloud.json", {
        "frame": measurement["frame"],
        "object_id": object_id,
        "camera": result["camera"],
        "sam3_prompt": result["sam3_prompt"],
        "pc": points.tolist(),
        "pc_color": colors.tolist(),
    })
    xyz = ", ".join(f"{value:.4f}" for value in measurement["surface_median_xyz_m"])
    print(f"[pickup] measure_object：执行成功，世界坐标 ({xyz}) m，有效点 {measurement['valid_points']} 个", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="包含任务指令和同帧头部相机 RGB-D 的目录")
    args = parser.parse_args()
    try:
        run(args.run_dir)
    except (OSError, ValueError, KeyError, RuntimeError, np.linalg.LinAlgError) as error:
        parser.exit(1, f"[pickup] 感知：执行失败，{error}\n")


if __name__ == "__main__":
    main()
