"""Run one local General Pickup episode with Qwen selecting every tool."""

import argparse
from dataclasses import dataclass, field
import json
import os
from pathlib import Path
import subprocess
import time

import align_table as table_tools
from agent.model_session import ModelSession
from agent.tool_loop import run_tool_loop
from pickup_capture import set_pickup_view
from tools.motion.playback import finalize_video
from tools.registry import pickup_registry


# RoboDojo copies the entry point into its policy directory.
PROJECT = Path(table_tools.__file__).resolve().parents[1]


def log(message):
    print(f"[pickup] {message}", flush=True)


def round_report_path(batch_dir, layout_id):
    return batch_dir / f"round_{layout_id + 1:02d}" / "pickup.json"


def arm_names(report):
    labels = {"left_arm": "左臂", "right_arm": "右臂"}
    return "、".join(labels[arm] for arm in report.get("arms_used", [])) or "未移动机械臂"


@dataclass
class PickupContext:
    task_env: object
    run_dir: Path
    instruction: str
    report: dict
    model: ModelSession
    scene_query: object
    roots: dict
    project: Path = PROJECT
    strategy: str = "multiview"
    required_lift_m: float = 0.10
    lift_height_m: float = 0.115
    observation: dict | None = None
    detections: dict = field(default_factory=dict)
    measurements: dict = field(default_factory=dict)
    candidates: dict = field(default_factory=dict)
    plans: dict = field(default_factory=dict)
    motion_attempts: list = field(default_factory=list)
    playback: object | None = None
    grasp_arm: str | None = None
    grasp_object_id: str | None = None
    last_grasp: dict | None = None
    passed: bool = False

    log = staticmethod(log)

    def pump(self):
        if not self.task_env.app.is_running():
            raise RuntimeError("仿真窗口已关闭")
        self.task_env.render()

    def run_worker(self, command):
        env = os.environ.copy()
        env.pop("PYTHONPATH", None)
        env["ROBODOJO_PICKUP_WORKER"] = "1"
        path = self.run_dir / "grasp_worker.log"
        with path.open("ab") as worker_log, subprocess.Popen(
            list(map(str, command)), cwd=self.project, env=env, stdout=worker_log, stderr=subprocess.STDOUT,
        ) as worker:
            deadline = time.monotonic() + 180
            try:
                while worker.poll() is None:
                    if time.monotonic() >= deadline:
                        raise RuntimeError(f"GraspGenX 超时，详见 {path}")
                    self.pump()
                    time.sleep(0.025)
            finally:
                if worker.poll() is None:
                    worker.terminate()
                    try:
                        worker.wait(timeout=3)
                    except subprocess.TimeoutExpired:
                        worker.kill()
            if worker.returncode:
                raise RuntimeError(f"GraspGenX 退出码 {worker.returncode}，详见 {path}")


def run_episode(task_env, run_dir, report):
    from omni.physx import get_physx_scene_query_interface

    # The description is available independently of capturing an RGB-D frame.
    instruction = task_env.obs_manager.instruction[0]
    if isinstance(instruction, (list, tuple)) and len(instruction) == 1:
        instruction = instruction[0]
    if not isinstance(instruction, str) or not instruction.strip():
        raise ValueError("RoboDojo 未提供可用的当局任务指令")
    # A one-file evaluation queue is numbered 0 by SeedManager, even for layout 8.
    layout_id = int(os.environ.get("ROBODOJO_PICKUP_LAYOUT", task_env.current_env_seed_map[0]))
    report.update(task="general_pickup", layout=layout_id, instruction=instruction,
                  tool_trace=str(run_dir / "tool_trace.jsonl"))
    log(f"RoboDojo 指令：{instruction}")
    (run_dir / "instruction.txt").write_text(instruction, encoding="utf-8")
    gui = os.environ.get("ROBODOJO_PICKUP_GUI") == "1"
    report["viewport"] = set_pickup_view(task_env, env_idx=0, gui=gui)
    if gui:
        log(f"仿真视角：{report['viewport']['message']}")

    layout = task_env.scene_manager.layout_manager
    target = layout.get_scene_object(0, layout.get_instance_name(0, "target"))
    if target is None:
        raise ValueError("仿真验收目标未加载")
    roots = {"target": str(target.usd_prim_path), "table": str(task_env.scene_manager._tables[0].prim_path)}
    query = get_physx_scene_query_interface()
    if query is None:
        raise ValueError("当前仿真没有启用 PhysX 场景查询")

    model = ModelSession(PROJECT, run_dir, lambda: ctx.pump())
    strategy = os.environ.get("ROBODOJO_PICKUP_STRATEGY", "multiview")
    ctx = PickupContext(task_env, run_dir, instruction, report, model, query, roots, strategy=strategy)
    report.update(strategy=strategy, max_turns=36)
    log(f"观察策略 · {strategy}")
    report["planning_attempts"] = ctx.motion_attempts
    try:
        with model:
            log("Qwen 读取任务，开始逐轮选择工具")
            result = run_tool_loop(ctx, pickup_registry(strategy), max_turns=report["max_turns"])
        report.update(passed=ctx.passed, qwen_turns=result["turns"], qwen_summary=result["summary"])
    finally:
        finalize_video(ctx)
        if "qwen_summary" not in report:
            report["passed"] = False
    if gui:
        end = time.monotonic() + 3
        while task_env.app.is_running() and time.monotonic() < end:
            task_env.render()
            time.sleep(0.03)


def eval_one_episode(TASK_ENV, model_client):
    output = Path(os.environ["ROBODOJO_P0_REPORT"])
    report = {"passed": False}
    batch_size = int(os.environ.get("ROBODOJO_PICKUP_BATCH_SIZE", "0"))
    if batch_size:
        layout_id = int(TASK_ENV.current_env_seed_map[0])
        if not 0 <= layout_id < batch_size:
            raise ValueError(f"布局 {layout_id} 超出本批次范围")
        output = round_report_path(output.parent, layout_id)
        output.parent.mkdir(exist_ok=True)
        report["layout"] = layout_id
        log(f"━━━━━━━━ 第 {layout_id + 1:02d}/{batch_size:02d} 轮 · 布局 {layout_id} ━━━━━━━━")
    try:
        run_episode(TASK_ENV, output.parent, report)
    except (OSError, RuntimeError, ValueError, KeyError) as exc:
        report.update(passed=False, error=str(exc))
        log(f"本回合未通过 · {exc}")
    except Exception as exc:
        # Keep the simulator's traceback and the cause in the per-layout report.
        report["error"] = f"{type(exc).__name__}: {exc}"
        report["passed"] = False
        log(f"本回合异常 · {report['error']}")
        raise
    finally:
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        if batch_size:
            status = "通过" if report["passed"] else "未通过"
            log(f"第 {layout_id + 1:02d}/{batch_size:02d} 轮{status} · {arm_names(report)}")
        log(f"报告 · {output}")


def require_runtime(parser):
    for name in (".venv-qwen-p0/bin/python", "2_harness/agent/model_session.py",
                 "5_references/GraspGenX/.venv/bin/python", "2_harness/generate_grasp_pose.py"):
        path = PROJECT / name
        if not path.is_file():
            parser.exit(1, f"[pickup] 模型运行文件不存在 · {path}\n")
    import torch

    if not torch.cuda.is_available():
        parser.exit(1, "[pickup] 当前进程无法访问 CUDA，请在可用的 NVIDIA GPU 环境中运行。\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=("multiview", "guided"), default="multiview",
                        help="multiview 同步多视角，guided 主摄优先和同臂侧拍")
    parser.add_argument("--seed", type=int, default=0, help="官方布局组，十轮批次使用 1")
    parser.add_argument("--layout", type=int, help="仅评测该编号的布局，例如 --seed 1 --layout 8")
    parser.add_argument("--headless", action="store_true", help="只录制画面，省略 Isaac Sim 窗口")
    parser.add_argument("--verbose", action="store_true", help="终端同时显示仿真的原始日志")
    args = parser.parse_args()
    layouts = ()
    variables = {"ROBODOJO_PICKUP_GUI": "0" if args.headless else "1",
                 "ROBODOJO_PICKUP_STRATEGY": args.strategy}
    if args.layout is not None:
        path = (PROJECT / "3_benchmark/RoboDojo/Assets/Eval_Layout/RoboDojo/arx_x5" /
                str(args.seed) / f"general_pickup_{args.layout}.json")
        if not path.is_file():
            parser.error(f"找不到指定的 General Pickup 布局 {path}")
        layouts = (path,)
        variables["ROBODOJO_PICKUP_LAYOUT"] = str(args.layout)
        log(f"单轮复测 · 第 {args.seed} 组 · 布局 {args.layout}")
    require_runtime(parser)
    try:
        output = table_tools.run_task_episode(
            __file__, task="general_pickup", run_prefix="robodojo_pickup_", report_name="pickup.json",
            variables=variables, gui=not args.headless, seed=args.seed, eval_layouts=layouts,
            quiet=not args.verbose, capture_depth=True, enable_scene_queries=True,
        )
        report = json.loads(output.read_text(encoding="utf-8"))
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        parser.exit(1, f"[pickup] 启动或运行失败 · {exc}\n")
    if not report["passed"]:
        parser.exit(1, f"[pickup] 挑战未通过 · {report.get('error', '未达到任务判分条件')} · {output}\n")
    log(f"PASS · General Pickup · {output}")


if __name__ == "__main__":
    main()
