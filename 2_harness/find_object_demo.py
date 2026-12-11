"""Run Qwen and find_object on a saved frame, with optional RGB-D measurement."""

import argparse
import json
import re
import tempfile
from datetime import datetime
from pathlib import Path

import torch
from PIL import Image
from transformers import (
    AutoModelForImageTextToText,
    AutoProcessor,
    Sam3VideoModel,
    Sam3VideoProcessor,
)

from measure_object import measure_object


ROOT = Path(__file__).resolve().parents[1]


def parse_object(raw):
    text = raw.strip()
    fence = re.fullmatch(
        r"```(?:json)?[ \t]*\r?\n([\s\S]*?)\r?\n```", text, re.IGNORECASE
    )
    value = json.loads(fence.group(1) if fence else text)
    if not isinstance(value, dict):
        raise ValueError("模型回复必须是一个 JSON 对象")
    return value


def validate_find_object(call):
    if set(call) != {"tool", "arguments"} or call["tool"] != "find_object":
        raise ValueError("仅接受 tool 为 find_object 的工具请求")
    args = call["arguments"]
    if not isinstance(args, dict) or set(args) != {"camera", "name", "color"}:
        raise ValueError("arguments 必须包含 camera、name、color")
    if args["camera"] != "head":
        raise ValueError("当前图片来自 head 相机")
    if not isinstance(args["name"], str) or not args["name"].strip():
        raise ValueError("name 必须是非空的物体名称")
    color = args["color"]
    if color is not None and (not isinstance(color, str) or not color.strip()):
        raise ValueError("color 必须是非空颜色名称或 null")


def generate(model, processor, messages, image=None):
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
    )
    inputs = processor(text=prompt, images=image, return_tensors="pt").to("cuda")
    if image is not None and "pixel_values" not in inputs:
        raise RuntimeError("图像未进入 Qwen 输入")
    tokenizer = processor.tokenizer
    # Stop at the assistant turn boundary, including if the model starts a new role.
    stop_ids = [tokenizer.eos_token_id, tokenizer.convert_tokens_to_ids("<|im_start|>"),
                tokenizer.convert_tokens_to_ids("<|endoftext|>")]
    with torch.inference_mode():
        outputs = model.generate(**inputs, max_new_tokens=128, do_sample=False,
                                 eos_token_id=stop_ids, pad_token_id=tokenizer.pad_token_id)
    return processor.batch_decode(
        outputs[:, inputs["input_ids"].shape[1] :], skip_special_tokens=True
    )[0].strip()


def load_sam3():
    checkpoint = ROOT / "1_models" / "sam3"
    processor = Sam3VideoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = Sam3VideoModel.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()
    return processor, model


def find_object(image, arguments, run_dir, *, sam3=None):
    """Run the local SAM3 checkpoint and save one PNG per nonempty mask."""
    name = arguments["name"].strip()
    color = arguments["color"]
    query = f"{color.strip()} {name}" if color is not None else name
    processor, model = load_sam3() if sam3 is None else sam3

    session = processor.init_video_session(inference_device="cuda", dtype=torch.bfloat16)
    processor.add_text_prompt(session, text=query)
    inputs = processor(images=image, return_tensors="pt")
    with torch.inference_mode():
        outputs = model(inference_session=session, frame=inputs.pixel_values[0])
        result = processor.postprocess_outputs(
            session, outputs, original_sizes=inputs.original_sizes
        )

    masks = result["masks"].cpu()
    if masks.ndim != 3 or tuple(masks.shape[1:]) != (image.height, image.width):
        raise RuntimeError("SAM3 掩码尺寸与原图不一致")

    objects = []
    for object_id, mask, box, score in zip(
        result["object_ids"].tolist(),
        masks,
        result["boxes"].tolist(),
        result["scores"].tolist(),
        strict=True,
    ):
        if not mask.any():
            continue
        Image.fromarray(mask.to(torch.uint8).numpy() * 255).save(run_dir / f"mask_{object_id}.png")
        objects.append({"id": object_id, "box_xyxy": box, "score": score})
    return {
        "camera": arguments["camera"],
        "sam3_prompt": query,
        "count": len(objects),
        "objects": objects,
    }


def write_json(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def measure_detected_object(model, processor, instruction, detection_result, rgbd_path, run_dir):
    messages = [
        {"role": "system", "content": (
            '根据任务和检测结果选择一个物体来测量。只返回一个 JSON 对象，格式为 '
            '{"tool":"measure_object","arguments":{"object_id":整数}}。'
            'object_id 必须来自对象的 id。box_xyxy 是 [左, 上, 右, 下]，单位为像素。'
            '图像 y 从上往下增大，检测框的下边坐标越大，越靠近画面下边缘。'
        )},
        {"role": "user", "content": (
            f"任务：{instruction}\nfind_object 结果：{json.dumps(detection_result, ensure_ascii=False)}"
        )},
    ]
    raw_call = generate(model, processor, messages)
    print(f"Qwen 测量请求: {raw_call}", flush=True)
    call = parse_object(raw_call)
    arguments = call.get("arguments")
    if (
        set(call) != {"tool", "arguments"} or call["tool"] != "measure_object"
        or not isinstance(arguments, dict) or set(arguments) != {"object_id"}
        or type(arguments["object_id"]) is not int
    ):
        raise ValueError("测量阶段需要 measure_object 请求和整数 object_id")
    object_id = arguments["object_id"]
    if object_id not in [obj["id"] for obj in detection_result["objects"]]:
        raise ValueError(f"Qwen 请求测量的物体编号 {object_id} 不在检测结果中")

    write_json(run_dir / "measure_call.json", {"raw": raw_call, "call": call})
    measurement = measure_object(object_id, rgbd_path=rgbd_path, detection_dir=run_dir)
    write_json(run_dir / "measure_result.json", measurement)
    print(f"实际测量结果: {json.dumps(measurement, ensure_ascii=False)}", flush=True)

    expected = {**measurement, "surface_median_xyz_m": [
        round(value, 4) for value in measurement["surface_median_xyz_m"]
    ]}
    report_messages = [
        {"role": "system", "content": (
            "根据 measure_object 返回报告测量结果。只输出一个 JSON 对象，"
            "逐字段复制结果里的 object_id、frame、surface_median_xyz_m、valid_points。"
            "坐标单位为米，照抄三个数字。"
        )},
        {"role": "user", "content": f"measure_object 结果：{json.dumps(expected, ensure_ascii=False)}"},
    ]
    raw_report = generate(model, processor, report_messages)
    print(f"Qwen 最终报告: {raw_report}", flush=True)
    report = parse_object(raw_report)
    if (
        report != expected
        or type(report["object_id"]) is not int
        or type(report["valid_points"]) is not int
        or any(type(value) not in (int, float) for value in report["surface_median_xyz_m"])
    ):
        raise ValueError(f"Qwen 报告与实际测量结果不符，预期 {expected}")
    write_json(run_dir / "qwen_report.json", {"raw": raw_report, "report": report})
    return object_id


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, help="RGB 图，测量时默认为 RGB-D 同目录的 cam_head.png")
    parser.add_argument("--rgbd", type=Path, help="启用测量时使用的同帧校正 RGB-D 文件")
    parser.add_argument("--instruction", default="找出桌上的白碗")
    parser.add_argument("--expect-count", type=int, help="单张测试图的预期检测数量")
    parser.add_argument("--expect-object-id", type=int, help="测量模式中用于验收的预期物体编号")
    args = parser.parse_args()
    if args.expect_object_id is not None and args.rgbd is None:
        parser.error("--expect-object-id 需要 --rgbd")
    if args.rgbd is not None:
        if not args.rgbd.is_file():
            parser.error(f"RGB-D 文件不存在: {args.rgbd}")
        paired_image = args.rgbd.parent / "cam_head.png"
        if args.image is not None and args.image.resolve() != paired_image.resolve():
            parser.error("--image 必须是 RGB-D 文件同目录的 cam_head.png")
        args.image = paired_image
    elif args.image is None:
        args.image = ROOT / "6_runs" / "qwen_p0" / "rgb.png"
    if not args.image.is_file():
        parser.error(f"找不到 RGB 图 {args.image}，请用 --image 指定图片，或用 --rgbd 指定已采集的同帧 RGB-D 文件")
    if not torch.cuda.is_available():
        parser.exit(1, "当前进程无法访问 CUDA，请在可用的 NVIDIA GPU 环境中运行。\n")

    with Image.open(args.image) as source:
        image = source.convert("RGB")
    runs_dir = ROOT / "6_runs"
    runs_dir.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix=f"find_object_{datetime.now():%Y%m%d_%H%M%S}_", dir=runs_dir))
    print(f"输出目录: {run_dir}", flush=True)
    checkpoint = ROOT / "1_models" / "Qwen3.5-4B"
    processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
    model = AutoModelForImageTextToText.from_pretrained(
        checkpoint, dtype=torch.bfloat16, local_files_only=True
    ).to("cuda").eval()

    call_messages = [
        {"role": "system", "content": (
            '当前只生成第一步的查找请求。从用户指令读取要找的物体类别和明确指定的颜色。'
            '如果指令要求移动物体，查找被移动的物体。选择编号、测量和报告坐标都在后续阶段处理。'
            '只返回一个 JSON 对象，顶层字段是 tool 和 arguments。tool 固定为 find_object。'
            'arguments 只含 camera、name、color。camera 固定为 head。'
            'name 将任务指定的类别译成小写英文单数。color 将指定颜色译成小写英文，任务未指定颜色时填 JSON null。'
        )},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.instruction}]},
    ]
    raw_call = generate(model, processor, call_messages, image=image)
    print(f"Qwen 工具请求: {raw_call}", flush=True)
    call = parse_object(raw_call)
    validate_find_object(call)
    write_json(run_dir / "tool_call.json", {
        "image": str(args.image.resolve()),
        "instruction": args.instruction,
        "raw": raw_call,
        "call": call,
    })

    tool_result = find_object(image, call["arguments"], run_dir)
    write_json(run_dir / "tool_result.json", tool_result)
    print(f"SAM3 实际检测数量: {tool_result['count']}", flush=True)

    if args.rgbd is not None:
        if args.expect_count is not None and tool_result["count"] != args.expect_count:
            raise ValueError(f"检测到 {tool_result['count']} 个物体，测试图的预期数量为 {args.expect_count}")
        if not tool_result["objects"]:
            raise ValueError("find_object 没有找到可测量的物体")
        object_id = measure_detected_object(model, processor, args.instruction, tool_result, args.rgbd, run_dir)
        if args.expect_object_id is not None and object_id != args.expect_object_id:
            raise ValueError(f"Qwen 选择了物体 {object_id}，测试预期编号为 {args.expect_object_id}")
        print(f"PASS: find_object -> measure_object -> Qwen 回报，物体 {object_id}")
        return

    report_messages = [
        {"role": "system", "content": (
            '根据实际工具结果报告找到几个物体。仅返回含整数 count 和数组 object_ids 的 JSON 对象。'
            'object_ids 按工具结果中的顺序复制每个物体的 id。空结果填 count 为 0，object_ids 为空数组。'
        )},
        {"role": "user", "content": f"任务：{args.instruction}\nfind_object 结果：{json.dumps(tool_result, ensure_ascii=False)}"},
    ]
    raw_report = generate(model, processor, report_messages)
    print(f"Qwen 最终报告: {raw_report}", flush=True)
    report = parse_object(raw_report)
    expected = {"count": tool_result["count"], "object_ids": [o["id"] for o in tool_result["objects"]]}
    if (
        report != expected
        or type(report["count"]) is not int
        or any(type(value) is not int for value in report["object_ids"])
    ):
        raise ValueError(f"Qwen 报告与实际工具结果不符，预期 {expected}")
    write_json(run_dir / "qwen_report.json", {"raw": raw_report, "report": report})

    if args.expect_count is not None and report["count"] != args.expect_count:
        raise ValueError(f"检测到 {report['count']} 个物体，测试图的预期数量为 {args.expect_count}")
    print(f"PASS: Qwen 请求 -> SAM3 检测 -> Qwen 回报，共 {report['count']} 个物体")


if __name__ == "__main__":
    main()
