"""Run the two perception strategies on paired General Pickup layouts."""

import argparse
import json
import math
from pathlib import Path
import subprocess
import sys
import tempfile


HERE = Path(__file__).resolve().parent
STRATEGIES = {"A": "multiview", "B": "guided"}
N = 10
BASELINE = 5


def log(message):
    print(f"[A/B] {message}", flush=True)


def trace_metrics(path):
    """Count stages reached per episode. Repeated requests count only once."""
    flags = dict(detected=False, inspected=False, fused=False, grasp_ready=False, lifted=False)
    turns = 0
    with path.open(encoding="utf-8") as stream:
        for turns, line in enumerate(stream, 1):
            event = json.loads(line)
            result = event["result"]
            if event["turn"] != turns or type(result["ok"]) is not bool:
                raise ValueError(f"{path} 第 {turns} 条记录无效")
            if not result["ok"] or result.get("unavailable"):
                error = result.get("error", "") + str(result.get("unavailable", ""))
                # GraspGenX also exits 1 for an empty set of feasible grasps.
                # Only explicit runtime errors should void such an episode.
                worker_log = path.with_name("grasp_worker.log")
                detail = (worker_log.read_text(encoding="utf-8", errors="replace")
                          if "GraspGenX 退出码" in error and worker_log.is_file() else "")
                if any(term in error + detail for term in ("CUDA out of memory", "CUDA error", "模型子进程",
                                                           "无法访问 CUDA", "未找到 GraspGenX 权重", "GraspGenX 超时",
                                                           "No such file or directory", "ModuleNotFoundError")):
                    raise ValueError(f"{path} 第 {turns} 轮执行异常 · {error}")
                if not result["ok"]:
                    continue
            request = event["reply"] or {}
            name = request.get("tool")
            if name == "find_object":
                flags["detected"] |= result["count"] > 0
            elif name == "generate_grasp_pose":
                flags["grasp_ready"] |= result["candidate_count"] > 0
                views = set(result.get("grasp_views", []))
                flags["fused"] |= "head" in views and bool(views & {"left_wrist", "right_wrist"})
            elif name == "move_arm":
                segment = request["arguments"]["segment"]
                flags["inspected"] |= segment == "inspect"
                flags["lifted"] |= segment == "lift"
    if not turns:
        raise ValueError(f"{path} 缺少工具记录")
    return flags


def load_batch(folder, strategy):
    """Use paths inside this run, even when a complete run has been moved."""
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    if (summary["task"], summary["strategy"], summary["seed"], summary["total"]) != (
            "general_pickup", strategy, 1, N):
        raise ValueError(f"{folder} 任务、策略或布局组与计划不符")
    if summary["run_error"] or summary["no_report"] or len(summary["rounds"]) != N:
        raise ValueError(f"{folder} 批次异常或报告缺失 · {summary['run_error'] or '请检查各轮报告'}")
    cases, metrics = {}, {}
    for row in summary["rounds"]:
        layout = row["layout"]
        label = f"{strategy} 布局 {layout}"
        position = row["initial_xyz_m"]
        if (type(layout) is not int or layout not in range(N) or layout in cases
                or row["round"] != layout + 1 or not row["target"] or not row["instruction"]
                or len(position) != 3 or not all(map(math.isfinite, position))):
            raise ValueError(f"{label} 布局信息不完整或重复")
        directory = folder / f"round_{layout + 1:02d}"
        pickup = json.loads((directory / "pickup.json").read_text(encoding="utf-8"))
        passed = pickup["passed"]
        if (type(passed) is not bool or pickup["layout"] != layout
                or pickup["instruction"] != row["instruction"]
                or pickup["strategy"] != strategy
                or row["status"] != ("passed" if passed else "failed")):
            raise ValueError(f"{label} 回合记录与批次汇总不符")
        # The normal failure mode is reaching the tool-turn budget. Crashes,
        # missing weights or terminated model workers invalidate the comparison.
        error = pickup.get("error")
        if error and not (error.startswith("Qwen 在 ") and "轮内未完成" in error):
            raise ValueError(f"{label} 执行异常 · {error}")
        flags = trace_metrics(directory / "tool_trace.jsonl")
        if passed and (not flags["lifted"] or pickup.get("robodojo_success") is not True):
            raise ValueError(f"{label} 缺少抬升或仿真判分依据")
        cases[layout] = {key: row[key] for key in ("layout", "target", "initial_xyz_m", "instruction")}
        if "layout_sha256" in row:
            cases[layout]["layout_sha256"] = row["layout_sha256"]
        if "max_turns" in pickup:
            cases[layout]["max_turns"] = pickup["max_turns"]
        metrics[layout] = {**flags, "passed": passed}
    counts = {key: sum(item[key] for item in metrics.values()) for key in metrics[0]}
    if summary["passed"] != counts["passed"] or summary["failed"] != N - counts["passed"]:
        raise ValueError(f"{strategy} 汇总与逐轮判分不符")
    return cases, metrics, counts


def compare(folder, min_passed=8):
    batches = {key: load_batch(folder / key, name) for key, name in STRATEGIES.items()}
    cases, a, _ = batches["A"]
    cases_b, b, _ = batches["B"]
    if cases != cases_b:
        mismatched = [i for i in range(N) if cases[i] != cases_b[i]]
        raise ValueError(f"两版布局、指令或工具轮数上限不一致，布局 {mismatched}")
    rows = [{**cases[i], "A": a[i], "B": b[i]} for i in range(N)]
    counts = {key: {"strategy": STRATEGIES[key], **values,
                    "success_pct": values["passed"] * 100 / N,
                    "delta_vs_baseline_pp": (values["passed"] - BASELINE) * 100 / N}
              for key, (_, _, values) in batches.items()}
    wins = {key: [i for i in range(N) if a[i]["passed"] != b[i]["passed"] and rows[i][key]["passed"]]
            for key in STRATEGIES}
    # Equal counts do not establish superiority. Use A as a stable tie-break for extra trials.
    best = max(STRATEGIES, key=lambda key: counts[key]["passed"])
    return {"complete": True, "seed": 1, "total_per_strategy": N, "historical_passed": BASELINE,
            "scores": counts, "wins_by_layout": wins, "ties": N - sum(map(len, wins.values())),
            "delta_B_minus_A_pp": (counts["B"]["passed"] - counts["A"]["passed"]) * 100 / N,
            "min_passed": min_passed,
            "extra_strategy": STRATEGIES[best] if counts[best]["passed"] >= min_passed else None,
            "rounds": rows}


def print_result(result):
    for key, score in result["scores"].items():
        log(f"{key} · {score['strategy']} · 找到候选 {score['detected']} · 完成补看 {score['inspected']} · "
            f"头腕融合生成抓姿 {score['fused']} · 有可选抓姿 {score['grasp_ready']} · "
            f"执行抬升 {score['lifted']} · 通过 {score['passed']}/{N} · "
            f"比历史 {BASELINE}/{N} {score['delta_vs_baseline_pp']:+.0f} 个百分点")
    for key, layouts in result["wins_by_layout"].items():
        targets = "、".join(result["rounds"][i]["target"] for i in layouts)
        log(f"仅 {key} 通过 · {targets or '无'}")
    log(f"B 相对 A {result['delta_B_minus_A_pp']:+.0f} 个百分点 · {result['ties']} 个布局结果相同")


def launch(script, strategy, folder, headless):
    command = [sys.executable, "-u", str(HERE / script), "--strategy", strategy, "--output-dir", str(folder)]
    if headless:
        command.append("--headless")
    code = subprocess.run(command, check=False).returncode
    if code in (130, -2):
        raise KeyboardInterrupt
    # A batch with ordinary task failures returns 1. Its reports still count.
    path = folder / "summary.json"
    if code not in (0, 1) or not path.is_file():
        raise RuntimeError(f"{strategy} 进程退出码 {code}，请检查批次输出 {folder}")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary["run_error"] or summary["no_report"]:
        raise RuntimeError(f"{strategy} 批次异常 · {summary['run_error'] or '报告缺失'} · {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    folders = parser.add_mutually_exclusive_group()
    folders.add_argument("--output-dir", type=Path, help="新建或空目录，依次写入 A 和 B")
    folders.add_argument("--compare-only", type=Path, help="只比较已有 A、B 两个子目录的报告，不启动仿真")
    parser.add_argument("--headless", action="store_true", help="关闭仿真窗口")
    parser.add_argument("--min-passed", type=int, default=8, choices=range(1, N + 1),
                        help="完整对比后触发扩测的最低通过数，默认 8")
    parser.add_argument("--no-extra", action="store_true", help="达标后也不扩测")
    args = parser.parse_args(argv)
    folder = args.compare_only or args.output_dir
    if folder is None:
        runs = HERE.parent / "6_runs"
        runs.mkdir(exist_ok=True)
        folder = Path(tempfile.mkdtemp(prefix="robodojo_pickup_ab_", dir=runs))
    folder = folder.resolve()
    if args.compare_only:
        if not folder.is_dir():
            parser.error(f"找不到对比目录 {folder}")
    else:
        folder.mkdir(parents=True, exist_ok=True)
        if any(folder.iterdir()):
            parser.error(f"请指定空目录，避免混用旧报告 {folder}")
    log(f"对比目录 · {folder}")
    path = folder / "comparison.json"
    try:
        if not args.compare_only:
            for key, name in STRATEGIES.items():
                log(f"开始 {key} · {name}")
                launch("run_general_pickup_batch.py", name, folder / key, args.headless)
        result = compare(folder, args.min_passed)
    except (RuntimeError, OSError, ValueError, TypeError, KeyError, AttributeError) as error:
        result = {"complete": False, "error": str(error)}
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    if not result["complete"]:
        parser.exit(1, f"[A/B] 对比未完成，不计算成功率，也不扩测 · {result['error']}\n")
    print_result(result)
    log(f"对比报告 · {path}")
    strategy = result["extra_strategy"]
    if args.compare_only or args.no_extra:
        return
    if not strategy:
        log(f"两个版本均未达到 {args.min_passed}/{N}，不扩测")
        return
    log(f"{strategy} 已达到扩测条件，开始测试其他布局")
    try:
        launch("run_general_pickup_extra.py", strategy, folder / "extra", args.headless)
    except (RuntimeError, OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"[A/B] 扩测未完成 · {error}\n")


if __name__ == "__main__":
    main()
