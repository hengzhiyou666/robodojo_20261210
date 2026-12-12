"""离线复盘一个或多个不重复的 General Pickup 批次。"""

import argparse
from collections import Counter
import json
from pathlib import Path


STAGES = {
    "observe": "观测", "detect": "检出", "measure": "测量", "candidates": "生成可用抓姿",
    "grasp": "抓取规划", "close": "闭爪", "lift": "执行抬升", "passed": "验收通过",
}
BLOCKED = {
    "observe": "未完成观测", "detect": "未检出候选", "measure": "未测得有效点",
    "candidates": "未生成可用抓姿", "grasp": "抓取规划未通过", "pregrasp": "未到达预抓位",
    "approach": "到达预抓位后未完成接近", "close": "未闭爪", "lift_plan": "未获得抬升计划",
    "lift": "未完成抬升", "passed": "验收未通过",
}
FAILURES = {
    "pregrasp": "预抓重叠", "approach": "接近重叠", "optimization": "轨迹优化失败", "other": "其他",
}


def grasp_failure(attempt):
    reason = attempt.get("reason", "")
    if "trajectory_optimization_failed" in reason:
        return "optimization"
    for segment in ("pregrasp", "approach"):
        if (attempt.get("stage") == segment and attempt.get("collision")) or (
                reason.startswith(segment) and "重叠" in reason):
            return segment
    return "other"


def read_trace(path):
    # One stage per episode, even when Qwen repeats the same tool after a failure.
    reached, attempts = set(), []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        event = json.loads(line)
        reply, result = event.get("reply") or {}, event["result"]
        tool, args = reply.get("tool"), reply.get("arguments", {})
        ok = result.get("ok") is True
        if tool == "check_motion":
            phase = args.get("phase", "unknown")
            attempts.append({"phase": phase, "status": "success" if ok else "failed",
                             "reason": result.get("error", "")})
            if phase in ("grasp", "lift") and ok:
                reached.add("grasp" if phase == "grasp" else "lift_plan")
        if not ok:
            continue
        if tool == "observe":
            reached.add("observe")
        elif tool == "find_object" and result.get("count", 0) > 0:
            reached.add("detect")
        elif tool == "measure_object" and result.get("valid_points", 0) > 0:
            reached.add("measure")
        elif tool == "generate_grasp_pose" and result.get("candidate_count", 0) > 0:
            reached.add("candidates")
        elif tool == "control_gripper" and args.get("command") == "close":
            reached.add("close")
        elif tool == "move_arm" and args.get("segment") in ("pregrasp", "approach", "lift"):
            reached.add(args["segment"])
    return reached, attempts


def review_round(folder, case):
    layout = case["layout"]
    row = {"layout": layout, "target": case["target"], "status": "no_report", "reached": []}
    if case["status"] == "no_report":
        row["error"] = case.get("error") or "汇总中无有效报告"
        return row, []
    directory = folder / f"round_{case['round']:02d}"
    try:
        report = json.loads((directory / "pickup.json").read_text(encoding="utf-8"))
        queue = case.get("queue_index", case["round"] - 1)
        # Early batches stored the queue index as pickup.layout. The summary
        # carries the actual filename number even when the batch starts at 10.
        if "queue_index" in report:
            matches = report["layout"] == layout and report["queue_index"] == queue
        else:
            matches = report["layout"] in (layout, queue)
        if not matches or type(report["passed"]) is not bool:
            raise ValueError("报告与计划布局不匹配，或缺少有效判分")
    except (OSError, ValueError, TypeError, KeyError) as exc:
        row["error"] = str(exc)
        return row, []

    row["status"] = "passed" if report["passed"] else "failed"
    try:
        reached, attempts = read_trace(directory / "tool_trace.jsonl")
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        row["trace_error"] = str(exc)
        reached, attempts = set(), []
    # Prefer actual planner invocations with structured collision details,
    # excluding requests rejected by argument validation before invocation.
    attempts = report.get("planning_attempts", attempts)
    row["grasp_failures"] = Counter(grasp_failure(a) for a in attempts
                                    if a["phase"] == "grasp" and a["status"] == "failed")
    if report["passed"]:
        reached.add("passed")
    elif "trace_error" not in row:
        # Report the next unmet milestone after the furthest completed one.
        # Later observation retries must not hide a failed lift.
        stages = list(BLOCKED)
        last = max((i for i, stage in enumerate(stages) if stage in reached), default=-1)
        row["stopped_at"] = stages[last + 1]
        if "lift" in reached:
            row["minimum_hold_rise_m"] = report.get("minimum_hold_rise_m")
    row["reached"] = [stage for stage in BLOCKED if stage in reached]
    return row, attempts


def review(folders):
    rows, motion, failures = {}, {}, Counter(dict.fromkeys(FAILURES, 0))
    for folder in folders:
        summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
        if summary["task"] != "general_pickup" or summary["total"] != len(summary["rounds"]):
            raise ValueError(f"{folder} 任务或回合数不匹配")
        for case in summary["rounds"]:
            layout = case["layout"]
            if layout in rows:
                raise ValueError(f"重复布局 {layout}，请仅合并互不重叠的批次")
            row, attempts = review_round(folder, case)
            rows[layout] = row
            failures.update(row.get("grasp_failures", {}))
            for attempt in attempts:
                counts = motion.setdefault(attempt["phase"], {"total": 0, "success": 0, "failed": 0})
                counts["total"] += 1
                counts[attempt["status"]] += 1
    return {
        "total": len(rows), "no_report": sum(r["status"] == "no_report" for r in rows.values()),
        "trace_errors": sum("trace_error" in r for r in rows.values()),
        "stages": {s: sum(s in r["reached"] for r in rows.values()) for s in STAGES},
        "check_motion": motion, "grasp_failures": failures, "rounds": [rows[i] for i in sorted(rows)],
    }


def print_review(data):
    print(f"共 {data['total']} 局，缺有效报告 {data['no_report']} 局，缺有效工具日志 {data['trace_errors']} 局")
    print(" · ".join(f"{label} {data['stages'][s]}" for s, label in STAGES.items()))
    for phase, counts in sorted(data["check_motion"].items()):
        print(f"check_motion {phase} · 共 {counts['total']} 次，成功 {counts['success']} 次，失败 {counts['failed']} 次")
    print("抓取规划失败 · " + " · ".join(f"{label} {data['grasp_failures'][k]}" for k, label in FAILURES.items()))
    for row in data["rounds"]:
        if row["status"] == "no_report":
            outcome = f"无有效报告 · {row['error']}"
        elif "trace_error" in row:
            outcome = ("通过" if row["status"] == "passed" else "未通过") + f" · 缺有效工具日志 · {row['trace_error']}"
        elif row["status"] == "passed":
            outcome = "通过"
        else:
            stop = row["stopped_at"]
            outcome = BLOCKED[stop]
            if stop == "grasp" and row["grasp_failures"]:
                outcome += " · " + "，".join(f"{FAILURES[k]} {v}" for k, v in row["grasp_failures"].items())
            if row.get("minimum_hold_rise_m") is not None:
                outcome += f" · 保持最低抬升 {row['minimum_hold_rise_m'] * 1000:.1f} mm"
        print(f"布局 {row['layout']:02d} · {row['target']} · {outcome}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="含 summary.json 的批测目录")
    parser.add_argument("--json", action="store_true", help="输出机器可读的 JSON")
    args = parser.parse_args(argv)
    try:
        data = review(args.folders)
    except (OSError, KeyError, ValueError, TypeError) as exc:
        parser.error(str(exc))
    if args.json:
        print(json.dumps(data, ensure_ascii=False, indent=2))
    else:
        print_review(data)


if __name__ == "__main__":
    main()
