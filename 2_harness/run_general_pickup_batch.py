"""Run a range or selection of General Pickup layouts in one Isaac Sim session."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path
import subprocess
import tempfile
import time

from align_table import run_task_episode
from run_general_pickup import PROJECT, arm_names, log, require_runtime, round_report_path


EVAL_SEED = 1
ROUND_COUNT = 10
STRATEGY = "multiview"


def select_layouts(*, start=None, count=None, layouts=None):
    if layouts is not None:
        if start is not None or count is not None:
            raise ValueError("--layouts 不能与 --start-layout 或 --count 同时使用")
        values = [item.strip() for item in layouts.split(",")]
        if not all(item.isdecimal() for item in values):
            raise ValueError("--layouts 需要用逗号分隔的非负整数")
        ids = [int(item) for item in values]
        if len(set(ids)) != len(ids):
            raise ValueError("--layouts 包含重复布局编号")
        # SeedManager sorts filenames by the numeric suffix, then assigns queue indices.
        return sorted(ids)
    start = 0 if start is None else start
    count = ROUND_COUNT if count is None else count
    if start < 0 or count <= 0:
        raise ValueError("--start-layout 不能为负数，--count 必须大于零")
    return range(start, start + count)


def load_cases(layout_dir, layout_ids=range(ROUND_COUNT)):
    layouts = []
    cases = []
    for queue_index, layout_id in enumerate(layout_ids):
        path = layout_dir / f"general_pickup_{layout_id}.json"
        data = path.read_bytes()
        scene = json.loads(data)
        target, = (record for records in scene["Rigid"].values() for record in records
                   if record.get("label") == "target")
        position = target["default_pos"]
        if len(position) != 3 or not all(map(math.isfinite, position)):
            raise ValueError(f"布局 {layout_id} 的目标位置无效")
        layouts.append(path)
        cases.append({"round": queue_index + 1, "queue_index": queue_index,
                      "layout": layout_id, "layout_file": path.name,
                      "layout_sha256": sha256(data).hexdigest(), "target": target["category"],
                      "initial_xyz_m": position})
    return layouts, cases


def summarize(run_dir, cases, elapsed, error):
    rounds = []
    for case in cases:
        path = round_report_path(run_dir, case["queue_index"])
        row = {**case, "status": "no_report"}
        if path.is_file():
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                if (report["layout"] != case["layout"] or report["queue_index"] != case["queue_index"]
                        or type(report["passed"]) is not bool):
                    raise ValueError("回合报告与计划布局不匹配")
            except (OSError, ValueError, KeyError, TypeError) as exc:
                row["error"] = str(exc)
            else:
                row.update(status="passed" if report["passed"] else "failed", report=str(path),
                           arms_used=report.get("arms_used", []), instruction=report.get("instruction"),
                           minimum_hold_rise_m=report.get("minimum_hold_rise_m"),
                           robodojo_success=report.get("robodojo_success"), video=report.get("video"),
                           error=report.get("error"))
        rounds.append(row)
    return {"task": "general_pickup", "strategy": STRATEGY, "seed": EVAL_SEED, "total": len(cases),
            "passed": sum(row["status"] == "passed" for row in rounds),
            "failed": sum(row["status"] == "failed" for row in rounds),
            "no_report": sum(row["status"] == "no_report" for row in rounds),
            "elapsed_s": round(elapsed, 1), "run_error": error, "rounds": rounds}


def print_summary(summary, path):
    labels = {"passed": "通过", "failed": "未通过", "no_report": "无有效回合报告"}
    log(f"========== General Pickup · 通过 {summary['passed']}/{summary['total']} · "
        f"未通过 {summary['failed']} · 无报告 {summary['no_report']} · 耗时 {summary['elapsed_s']:.1f} 秒 ==========")
    for row in summary["rounds"]:
        height = row.get("minimum_hold_rise_m")
        rise = f" · 保持期间最低抬升 {height * 1000:.1f} mm" if height is not None else ""
        reason = f" · {row['error']}" if row.get("error") else ""
        log(f"第 {row['round']:02d} 轮 · 布局 {row['layout']} · {row['target']} · {labels[row['status']]} · "
            f"{arm_names(row)}{rise}{reason}")
    log(f"汇总报告 · {path}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--start-layout", type=int, help="连续评测的起始布局编号，默认 0")
    parser.add_argument("--count", type=int, help=f"连续评测的布局数量，默认 {ROUND_COUNT}")
    parser.add_argument("--layouts", help="指定布局编号，如 1,5,12，按官方编号升序评测")
    parser.add_argument("--list", action="store_true", help="预览选中布局的目标和位置，无需启动仿真")
    parser.add_argument("--headless", action="store_true", help="只录制画面，省略 Isaac Sim 窗口")
    parser.add_argument("--verbose", action="store_true", help="终端同时显示仿真的原始日志")
    args = parser.parse_args(argv)
    try:
        layout_ids = select_layouts(start=args.start_layout, count=args.count, layouts=args.layouts)
    except ValueError as exc:
        parser.error(str(exc))
    layout_dir = PROJECT / "3_benchmark/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5" / str(EVAL_SEED)
    try:
        layouts, cases = load_cases(layout_dir, layout_ids)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"[pickup] 无法读取第 {EVAL_SEED} 组官方布局 · {exc}\n")
    if args.list:
        for case in cases:
            x, y, _ = case["initial_xyz_m"]
            side = "左侧" if x < 0 else "右侧"
            log(f"第 {case['round']:02d} 轮 · 布局 {case['layout']} · {case['target']} · {side} · XY ({x:+.3f}, {y:+.3f}) m")
        return

    require_runtime(parser)
    runs_dir = PROJECT / "6_runs"
    runs_dir.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="robodojo_pickup_batch_", dir=runs_dir))
    plan = run_dir / "plan.json"
    plan.write_text(json.dumps({"seed": EVAL_SEED, "strategy": STRATEGY, "rounds": cases},
                               ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    log(f"General Pickup · {len(cases)} 轮 · 官方布局组 {EVAL_SEED} · {run_dir}")
    started = time.monotonic()
    error = None
    interrupted = False
    try:
        run_task_episode(
            Path(__file__).with_name("run_general_pickup.py"), task="general_pickup",
            run_prefix="robodojo_pickup_batch_", report_name=plan.name, run_dir=run_dir, eval_layouts=layouts,
            variables={"ROBODOJO_PICKUP_BATCH_SIZE": str(len(cases)), "ROBODOJO_PICKUP_GUI": str(int(not args.headless))},
            gui=not args.headless, quiet=not args.verbose, enable_scene_queries=True, capture_depth=True, seed=EVAL_SEED,
        )
    except KeyboardInterrupt:
        error = "用户中断"
        interrupted = True
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        # The launcher prints the simulator tail on a nonzero exit.
        error = f"仿真退出码 {exc.returncode}" if isinstance(exc, subprocess.CalledProcessError) else str(exc)
    if error:
        log(error)
    summary = summarize(run_dir, cases, time.monotonic() - started, error)
    path = run_dir / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(summary, path)
    if interrupted:
        parser.exit(130)
    if error or summary["passed"] != len(cases):
        parser.exit(1)


if __name__ == "__main__":
    main()
