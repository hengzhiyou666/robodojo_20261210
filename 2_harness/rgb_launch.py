"""Local launcher. Only the benchmark process opens layout data or evaluates actions.

A standard XPolicyLab policy server receives observations via WebSocket. The
launcher handles filenames and simulator results only. Never pass them to the
agent or adapt the run to preceding episode outcomes.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager, ExitStack
from hashlib import sha256
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import tempfile
import time

import yaml


PROJECT = Path(__file__).resolve().parents[1]
TASK = "general_pickup"


def log(message):
    print(f"[pickup] {message}", flush=True)


def select_layouts(start=None, count=None, layouts=None):
    if layouts is not None:
        if start is not None or count is not None:
            raise ValueError("--layouts 不能和 --start-layout 或 --count 同时使用")
        ids = [int(s.strip()) for s in layouts.split(",")]
        if min(ids) < 0 or len(set(ids)) != len(ids):
            raise ValueError("布局编号须为不重复的非负整数")
        return sorted(ids)
    start = 0 if start is None else start
    count = 10 if count is None else count
    if start < 0 or count < 1:
        raise ValueError("起始布局须为非负整数，数量须为正整数")
    return list(range(start, start + count))


def layout_files(benchmark, seed, ids):
    directory = benchmark / "Assets/Eval_Layout/RoboDojo/arx_x5" / str(seed)
    files = [directory / f"{TASK}_{i}.json" for i in ids]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"找不到官方布局文件 {path.name}，布局组 {seed}")
    return files


def read_yaml(path):
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def rgb_config(config_dir):
    config = read_yaml(config_dir / "arx_x5.yml")
    config["observation"]["vision"] = dict(
        shape=True, intrinsic_matrix=True, extrinsic_matrix=True,
        depth=False, approximate_depth=False,
    )
    # An enabled non-RGB annotator would still collect unwanted data even if
    # the corresponding observation were discarded before transmission.
    cameras = read_yaml(config_dir / "camera" / (config["config"]["camera"] + ".yml"))
    for name, settings in cameras["annotator"].items():
        for key, value in settings.items():
            if key != "enabled" and (not isinstance(value, dict) or value.get("type") != "rgb"):
                raise ValueError(f"请使用原版 RGB 相机配置，发现额外通道 {name}.{key}")
    return config


@contextmanager
def stage(project, benchmark, files, seed, *, subset):
    """Install a temporary adapter and a fresh config without editing any existing files."""
    policies = benchmark / "XPolicyLab/policy"
    source = project / "2_harness/rgb_policy"
    config_dir = benchmark / "env_cfg"
    config = rgb_config(config_dir)
    with ExitStack() as stack:
        policy = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=policies, prefix="rgb_policy_")))
        for f in ("eval.sh", "setup_eval_env_client.sh"):
            shutil.copyfile(policies / "demo_policy" / f, policy / f)
        for f in ("deploy.py", "model.py", "__init__.py", "observation.py", "setup_eval_policy_server.sh"):
            shutil.copyfile(source / f, policy / f)
        deploy = read_yaml(source / "deploy.yml")
        deploy.update(policy_name=policy.name, eval_batch=False)
        (policy / "deploy.yml").write_text(yaml.safe_dump(deploy), encoding="utf-8")
        if subset:
            # For a custom subset SeedManager assigns indices in numeric filename order.
            layout_root = benchmark / "Assets/Eval_Layout/RoboDojo"
            queue = Path(stack.enter_context(tempfile.TemporaryDirectory(dir=layout_root, prefix="rgb_subset_")))
            folder = queue / str(seed)
            folder.mkdir()
            for path in files:
                (folder / path.name).symlink_to(path.resolve(strict=True))
            config["config_name"] = queue.name
        new_cfg = config_dir / (policy.name + ".yml")
        with new_cfg.open("x", encoding="utf-8") as stream:
            stack.callback(new_cfg.unlink, missing_ok=True)
            yaml.safe_dump(config, stream, sort_keys=False)
        yield policy, config


def environment(project, benchmark, run, headless):
    env = os.environ.copy()
    conda = env.get("CONDA_EXE") or shutil.which("conda") or Path.home() / "miniconda3/bin/conda"
    env.update(
        PYTHONPATH=os.pathsep.join(map(str, [project / "2_harness", benchmark])),
        PATH=str(Path(conda).parent) + os.pathsep + env["PATH"],
        PYTHONUNBUFFERED="1", EVAL_ENV_TYPE="sim", RGB_POLICY_RUN_DIR=str(run),
        ROBODOJO_EVAL_GUI="0" if headless else "1", ROBODOJO_RUN_ID=run.name,
        OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
    )
    for key in ("NO_PROXY", "no_proxy"):
        env[key] = ",".join(filter(None, (env.get(key), "localhost,127.0.0.1,::1")))
    # Optional local shim for a venv inheriting Isaac's legacy websockets.
    # Only the server uses websockets.asyncio. Leave Kit's dependencies alone.
    ws_root = project / "6_runs/rgb_ws_py311"
    if (ws_root / "websockets/asyncio/server.py").is_file():
        env.setdefault("RGB_POLICY_EXTRA_FOLDERS", str(ws_root))
    return env


def run_with_log(cmd, benchmark, env, path, verbose):
    with path.open("wb") as output, subprocess.Popen(
        cmd, cwd=benchmark, env=env, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, start_new_session=True,
    ) as process:
        try:
            for line in process.stdout:
                output.write(line)
                output.flush()
                if verbose or any(m in line for m in (b"[rgb]", b"[pickup]", b"Success nums:", b"[MAIN]")):
                    print(line.decode(errors="replace"), end="", flush=True)
            status = process.wait()
        except BaseException:
            # Ctrl+C reaches this foreground process. End the entire dedicated
            # group, including the official WS server and any model subprocesses.
            try:
                os.killpg(process.pid, signal.SIGTERM)
                process.wait(timeout=8)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            raise
    if status:
        raise RuntimeError(f"仿真启动器退出码 {status}，详见 {path}")


def summarize(result, ids, subset):
    """Only consume the evaluator's final per-episode booleans, never policy claims."""
    details = result["details"]
    if not isinstance(details, dict) or len(details) > len(ids) or result["eval_time"] != len(details):
        raise ValueError("评测结果与回合数量不一致")
    rounds, seen = [], set()
    for n in range(len(details)):
        item = details[str(n)]
        key = item["layout_id"]
        if type(key) is not int or key < 0 or key in seen or (subset and key >= len(ids)):
            raise ValueError("无效或重复的布局编号")
        seen.add(key)
        passed = item["success"]
        if type(passed) is not bool:
            raise ValueError("官方回合结果必须为布尔值")
        rounds.append(dict(round=n + 1, layout=ids[key] if subset else key, passed=passed))
    good = sum(r["passed"] for r in rounds)
    return dict(total=len(ids), completed=len(rounds), passed=good, failed=len(rounds)-good,
                no_report=len(ids)-len(rounds), rounds=rounds)


def launch(project, args, ids, subset):
    benchmark = project / "3_benchmark/RoboDojo"
    files = layout_files(benchmark, args.seed, ids)
    if args.list:
        for i, path in enumerate(files, 1):
            log(f"第 {i:02d} 轮 · {path.name}")
        return 0

    runs = project / "6_runs"
    runs.mkdir(exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="rgb_pickup_", dir=runs))
    env = environment(project, benchmark, run, args.headless)
    log(f"General Pickup · {len(ids)} 轮 · 官方布局组 {args.seed} · {run}")
    log(f"仿真日志 {run / 'simulator.log'}")
    if not args.headless and "ROBODOJO_EVAL_GUI" not in (benchmark / "scripts/eval_policy.sh").read_text():
        log("当前官方启动器只支持无界面模式。可查看录像。")

    with stage(project, benchmark, files, args.seed, subset=subset) as (policy, config):
        result_path = (benchmark / "eval_result/RoboDojo" / TASK / policy.name / config["config_name"] /
                       f"{args.seed}_ckpt_name=rgb,action_type=joint" / run.name / "_result.json")
        cmd = ["bash", "scripts/robodojo.sh", "eval", "--policy-dir", str(policy),
               "--task", TASK, "--ckpt", "rgb", "--env-cfg", policy.name, "--action-type", "joint",
               "--policy-env", str(project / ".venv-qwen-p0"), "--eval-env", env.get("ROBODOJO_SIM_ENV", "RoboDojo"),
               "--seed", str(args.seed), "--eval-num", str(len(ids))]
        sources = [p for package in ("rgb_agent", "rgb_policy")
                   for p in (project / "2_harness" / package).rglob("*")
                   if p.suffix in (".py", ".sh", ".yml") and "bench" not in p.parts]
        plan = dict(seed=args.seed, requested=ids, subset=subset, result_file=str(result_path), config=config,
                    sha256={str(p.relative_to(project)): sha256(p.read_bytes()).hexdigest() for p in sorted(sources)})
        (run / "plan.json").write_text(json.dumps(plan, indent=2) + "\n", encoding="utf-8")
        if args.dry_run:
            subprocess.run(cmd + ["--dry-run"], cwd=benchmark, env=env, check=True)
            log("预检完成，未启动模型或仿真")
            return 0
        start = time.monotonic()
        error, code = None, 0
        try:
            run_with_log(cmd, benchmark, env, run / "simulator.log", args.verbose)
        except KeyboardInterrupt:
            error, code = "用户中断", 130
        except (RuntimeError, OSError) as exc:
            error, code = str(exc), 2
        counts = summarize(dict(details={}, eval_time=0), ids, subset)
        try:
            counts = summarize(json.loads(result_path.read_text(encoding="utf-8")), ids, subset)
        except (OSError, ValueError, KeyError, TypeError) as exc:
            error, code = error or f"官方结果无效或缺失 · {exc}", code or 2
        if counts["no_report"]:
            error, code = error or "未取得全部请求的回合结果", code or 2
        summary = dict(**counts, task=TASK, seed=args.seed, result_file=str(result_path),
                       elapsed_s=round(time.monotonic() - start, 1), run_error=error)
        output = run / "summary.json"
        output.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        if error:
            log(error)
        log(f"官方判分 · 通过 {counts['passed']}/{counts['completed']} · 未通过 {counts['failed']} · "
            f"无报告 {counts['no_report']} · 耗时 {summary['elapsed_s']} 秒")
        log(f"汇总报告 {output}")
        return code or int(bool(counts["failed"]))


def main(*, batch, argv=None):
    parser = argparse.ArgumentParser(description="使用三路 RGB 和官方相机标定评测 General Pickup")
    parser.add_argument("--seed", type=int, default=1 if batch else 0, help="官方布局组")
    if batch:
        parser.add_argument("--start-layout", type=int, help="起始布局编号，默认 0")
        parser.add_argument("--count", type=int, help="回合数量，默认 10")
        parser.add_argument("--layouts", help="指定布局编号，例如 1,5,12，按编号升序评测")
    else:
        parser.add_argument("--layout", type=int, help="只评测该编号的布局")
    parser.add_argument("--list", action="store_true", help="只列出布局文件名，不打开文件")
    parser.add_argument("--headless", action="store_true", help="无界面执行")
    parser.add_argument("--verbose", action="store_true", help="同时打印仿真原始日志")
    parser.add_argument("--dry-run", action="store_true", help="仅检查配置和官方启动命令")
    args = parser.parse_args(argv)
    if args.seed < 0:
        parser.error("布局组不能为负")
    try:
        if batch:
            ids = select_layouts(args.start_layout, args.count, args.layouts)
            subset = bool(args.start_layout) or args.layouts is not None
        else:
            ids = select_layouts(args.layout, 1)
            subset = args.layout is not None
        code = launch(PROJECT, args, ids, subset)
    except (ValueError, KeyError, OSError, subprocess.CalledProcessError) as exc:
        parser.error(str(exc))
    raise SystemExit(code)
