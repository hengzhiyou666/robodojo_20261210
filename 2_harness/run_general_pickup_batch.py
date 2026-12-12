"""Run ten General Pickup layouts in one Isaac Sim session."""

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


def load_cases(layout_dir):
    layouts = [layout_dir / f"general_pickup_{index}.json" for index in range(ROUND_COUNT)]
    cases = []
    for index, path in enumerate(layouts):
        scene = json.loads(path.read_text(encoding="utf-8"))
        target, = (record for records in scene["Rigid"].values() for record in records
                   if record.get("label") == "target")
        position = target["default_pos"]
        if len(position) != 3 or not all(map(math.isfinite, position)):
            raise ValueError(f"布局 {index} 的目标位置无效")
        cases.append({"round": index + 1, "layout": index, "target": target["category"],
                      "layout_file": path.name, "layout_sha256": sha256(path.read_bytes()).hexdigest(),
                      "initial_xyz_m": position})
    if len({case["target"] for case in cases}) != ROUND_COUNT:
        raise ValueError("当前资产中这十个布局的目标类别有重复")
    if len({tuple(case["initial_xyz_m"][:2]) for case in cases}) != ROUND_COUNT:
        raise ValueError("当前资产中这十个布局的目标 XY 位置有重复")
    return layouts, cases


def summarize(run_dir, cases, elapsed, error):
    rounds = []
    for case in cases:
        path = round_report_path(run_dir, case["layout"])
        row = {**case, "status": "no_report"}
        if path.is_file():
            try:
                report = json.loads(path.read_text(encoding="utf-8"))
                if report["layout"] != case["layout"] or type(report["passed"]) is not bool:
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
    return {"task": "general_pickup", "seed": EVAL_SEED, "total": len(cases),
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
        log(f"第 {row['round']:02d} 轮 · {row['target']} · {labels[row['status']]} · "
            f"{arm_names(row)}{rise}{reason}")
    log(f"汇总报告 · {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("multiview", "guided"), default="multiview")
    parser.add_argument("--output-dir", type=Path, help="空目录或新建报告目录")
    parser.add_argument("--list", action="store_true", help="预览十轮目标和位置，无需启动仿真")
    parser.add_argument("--headless", action="store_true", help="只录制画面，省略 Isaac Sim 窗口")
    parser.add_argument("--verbose", action="store_true", help="终端同时显示仿真的原始日志")
    args = parser.parse_args()
    layout_dir = PROJECT / "3_benchmark/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5" / str(EVAL_SEED)
    try:
        layouts, cases = load_cases(layout_dir)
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
    if args.output_dir:
        run_dir = args.output_dir.expanduser().resolve()
        run_dir.mkdir(parents=True, exist_ok=True)
        if any(run_dir.iterdir()):
            parser.error(f"报告目录非空，已保留原有文件 · {run_dir}")
    else:
        run_dir = Path(tempfile.mkdtemp(prefix="robodojo_pickup_batch_", dir=runs_dir))
    plan = run_dir / "plan.json"
    plan.write_text(json.dumps({"seed": EVAL_SEED, "strategy": args.strategy, "rounds": cases}, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    log(f"General Pickup · {args.strategy} · {len(cases)} 轮 · 官方布局组 {EVAL_SEED} · {run_dir}")
    started = time.monotonic()
    error = None
    interrupted = False
    try:
        run_task_episode(
            Path(__file__).with_name("run_general_pickup.py"), task="general_pickup",
            run_prefix="robodojo_pickup_batch_", report_name=plan.name, run_dir=run_dir, eval_layouts=layouts,
            variables={"ROBODOJO_PICKUP_BATCH_SIZE": str(len(cases)), "ROBODOJO_PICKUP_GUI": str(int(not args.headless)),
                       "ROBODOJO_PICKUP_STRATEGY": args.strategy},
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
    summary["strategy"] = args.strategy
    path = run_dir / "summary.json"
    path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print_summary(summary, path)
    if interrupted:
        parser.exit(130)
    if error or summary["passed"] != len(cases):
        parser.exit(1)


if __name__ == "__main__":
    main()
