"""Run the next twenty public General Pickup layouts after the paired comparison."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import time

from align_table import run_task_episode
from run_general_pickup import PROJECT, log, require_runtime
from run_general_pickup_batch import EVAL_SEED, ROUND_COUNT, print_summary, summarize


EXTRA_COUNT = 20


def load_extra_cases(layout_dir):
    # Match SeedManager's numerical ordering. Do not condition selection on
    # target, position, reachability or the success of a previous episode.
    available = []
    for path in layout_dir.iterdir():
        match = re.fullmatch(r"general_pickup_(\d+)\.json", path.name)
        if match and int(match[1]) >= ROUND_COUNT:
            available.append((int(match[1]), path))
    selected = sorted(available)[:EXTRA_COUNT]
    if not selected:
        raise ValueError("没有找到十轮对比之外的官方 General Pickup 布局")
    if len({number for number, _ in selected}) != len(selected):
        raise ValueError("扩测布局编号重复")

    layouts, cases = [], []
    for index, (number, path) in enumerate(selected):
        data = path.read_bytes()
        scene = json.loads(data)
        target, = (obj for group in scene["Rigid"].values() for obj in group if obj.get("label") == "target")
        position = target["default_pos"]
        if len(position) != 3 or not all(map(math.isfinite, position)):
            raise ValueError(f"布局 {number} 的目标位置无效")
        cases.append({"round": index + 1, "queue_index": index, "layout": number,
                      "layout_file": path.name, "layout_sha256": sha256(data).hexdigest(),
                      "target": target["category"], "initial_xyz_m": position})
        layouts.append(path)
    return layouts, cases


def summarize_extra(run_dir, cases, elapsed, error, strategy):
    # The temporary SeedManager queue is zero-based, even for file 10.
    # Match each pickup.json by its actual queue index, including after skips.
    queued = [{**case, "layout": case["queue_index"]} for case in cases]
    result = summarize(run_dir, queued, elapsed, error)
    result.update(strategy=strategy, split="extra")
    for row, case in zip(result["rounds"], cases, strict=True):
        row["layout"] = case["layout"]
    return result


def output_directory(path):
    if path is None:
        runs = PROJECT / "6_runs"
        runs.mkdir(exist_ok=True)
        return Path(tempfile.mkdtemp(prefix="robodojo_pickup_extra_", dir=runs))
    directory = path.expanduser().resolve()
    directory.mkdir(parents=True, exist_ok=True)
    if any(directory.iterdir()):
        raise ValueError(f"扩测目录非空，已保留原有文件 · {directory}")
    return directory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("multiview", "guided"), default="multiview")
    parser.add_argument("--output-dir", type=Path, help="空目录或待创建的报告目录")
    parser.add_argument("--list", action="store_true", help="仅预览扩测布局")
    parser.add_argument("--headless", action="store_true", help="只录制画面，省略 Isaac Sim 窗口")
    args = parser.parse_args()
    layout_dir = PROJECT / "3_benchmark/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5" / str(EVAL_SEED)
    try:
        layouts, cases = load_extra_cases(layout_dir)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"[pickup] 读取扩测布局失败 · {exc}\n")
    if args.list:
        for case in cases:
            log(f"扩测第 {case['round']:02d} 轮 · 组 {EVAL_SEED} · {case['layout_file']} · {case['target']}")
        return

    require_runtime(parser)
    try:
        run_dir = output_directory(args.output_dir)
        plan = run_dir / "plan.json"
        plan.write_text(json.dumps({"task": "general_pickup", "split": "extra", "seed": EVAL_SEED,
                                    "strategy": args.strategy, "rounds": cases}, ensure_ascii=False,
                                   indent=2, allow_nan=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.exit(1, f"[pickup] 创建扩测计划失败 · {exc}\n")
    log(f"General Pickup 扩测 · {args.strategy} · {len(cases)} 轮 · 官方组 {EVAL_SEED} · {run_dir}")
    started = time.monotonic()
    error = None
    interrupted = False
    try:
        run_task_episode(
            Path(__file__).with_name("run_general_pickup.py"), task="general_pickup",
            run_prefix="robodojo_pickup_extra_", report_name=plan.name, run_dir=run_dir, eval_layouts=layouts,
            variables={"ROBODOJO_PICKUP_BATCH_SIZE": str(len(cases)),
                       "ROBODOJO_PICKUP_GUI": str(int(not args.headless)),
                       "ROBODOJO_PICKUP_STRATEGY": args.strategy},
            gui=not args.headless, quiet=True, enable_scene_queries=True, capture_depth=True, seed=EVAL_SEED,
        )
    except KeyboardInterrupt:
        error, interrupted = "用户中断", True
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        error = f"仿真退出码 {exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else str(exc)
    if error:
        log(error)
    summary = summarize_extra(run_dir, cases, time.monotonic() - started, error, args.strategy)
    path = run_dir / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(summary, path)
    if interrupted:
        parser.exit(130)
    if error or summary["passed"] != len(cases):
        parser.exit(1)


if __name__ == "__main__":
    main()
