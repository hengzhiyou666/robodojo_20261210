"""Match the cuRobo table cuboid to the live table in the RoboDojo bottle scene."""

import argparse
from collections import deque
from contextlib import ExitStack
from copy import deepcopy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np


def align_table(task_env, arm_name, env_idx=0):
    """Update the selected arm's motion-planning world and report the loaded cuboid."""
    from utils.transformer import matrix_to_pose, pose_to_matrix

    manager = task_env.robot_manager
    arm = manager.get_robot_by_arm_name(arm_name)
    base_pose = manager.get_link_pose(arm, arm.base_link, env_idx_list=[env_idx], is_relative=False)[env_idx]
    world_from_base = pose_to_matrix(base_pose)

    table = task_env.scene_manager._tables[env_idx]
    if table is None:
        raise ValueError(f"环境 {env_idx} 没有桌板")
    center, orientation = table.get_world_pose()
    dims = np.asarray(table.get_local_scale(), dtype=float)
    if dims.shape != (3,) or not np.isfinite(dims).all() or (dims <= 0).any():
        raise ValueError(f"桌板尺寸无效: {dims}")
    world_from_table = pose_to_matrix(np.concatenate((center, orientation)))
    base_from_table = np.linalg.solve(world_from_base, world_from_table)

    planner = manager.planner[arm.robot_name].motion_planner
    checker = planner.scene_collision_checker
    scene = deepcopy(checker.scene_model)
    table_box = next((box for box in scene.cuboid if box.name == "table"), None)
    if table_box is None:
        raise ValueError("cuRobo 场景中找不到原有的 table 碰撞盒")
    previous_dims = list(table_box.dims)
    before_top_z = (
        world_from_base @ pose_to_matrix(table_box.pose) @ [0, 0, previous_dims[2] / 2, 1]
    )[2]

    table_box.dims = dims.tolist()
    table_box.pose = matrix_to_pose(base_from_table).tolist()
    planner.update_world(scene)

    # Read back the active GPU buffer, which stores each cuboid's inverse pose.
    cuboids = checker.data.cuboids
    index = cuboids.get_idx("table", env_idx=0)
    actual_dims = cuboids.dims[0, index, :3].detach().cpu().numpy()
    table_from_base = pose_to_matrix(cuboids.inv_pose[0, index, :7].detach().cpu().numpy())
    actual_base_from_table = np.linalg.inv(table_from_base)
    actual_world_from_table = world_from_base @ actual_base_from_table
    if not np.allclose(actual_dims, dims, rtol=0, atol=1e-5) or not np.allclose(
        actual_world_from_table, world_from_table, rtol=0, atol=1e-5
    ):
        raise ValueError("cuRobo 碰撞缓存读回的桌板尺寸或位姿与仿真桌板不一致")

    world_top = world_from_table @ [0, 0, dims[2] / 2, 1]
    collision_top = actual_world_from_table @ [0, 0, float(actual_dims[2]) / 2, 1]
    return {
        "arm": arm_name,
        "arm_base_pose_world": np.asarray(base_pose).tolist(),
        "table_dims_m": dims.tolist(),
        "collision_box_dims_before_m": previous_dims,
        "collision_box_dims_after_m": actual_dims.tolist(),
        "table_pose_world": matrix_to_pose(world_from_table).tolist(),
        "collision_box_pose_arm_base": matrix_to_pose(actual_base_from_table).tolist(),
        "table_top_center_world_m": world_top[:3].tolist(),
        "collision_box_top_z_before_m": float(before_top_z),
        "collision_box_top_z_after_m": float(collision_top[2]),
    }


def eval_one_episode(TASK_ENV, model_client):
    report = align_table(TASK_ENV, os.environ["ROBODOJO_TABLE_ARM"])
    report["layout_id"] = int(TASK_ENV.current_env_seed_map[0])
    output = Path(os.environ["ROBODOJO_P0_REPORT"])
    output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    before = report["collision_box_top_z_before_m"]
    after = report["collision_box_top_z_after_m"]
    dims = " × ".join(f"{length:.3f}" for length in report["table_dims_m"])
    print(f"[table] {report['arm']} 桌板尺寸 {dims} m", flush=True)
    print(f"[table] PASS: 碰撞盒顶面 Z {before:.4f} -> {after:.4f} m", flush=True)
    print(f"[table] 验收报告 {output}", flush=True)


def run_bottle_episode(deploy_file, *, run_prefix, report_name, variables, enable_scene_queries=False):
    return run_task_episode(
        deploy_file, task="put_bottles_into_dustbin", run_prefix=run_prefix, report_name=report_name,
        variables=variables, enable_scene_queries=enable_scene_queries,
    )


def run_task_episode(
    deploy_file, *, task, run_prefix, report_name, variables, gui=False, quiet=False,
    enable_scene_queries=False, capture_depth=False, seed=0, run_dir=None, eval_layouts=(),
):
    """Evaluate through a temporary XPolicyLab adapter and optional fixed layout set."""
    project = Path(__file__).resolve().parents[1]
    benchmark = project / "3_benchmark" / "RoboDojo"
    policy_root = benchmark / "XPolicyLab" / "policy"
    env = {**os.environ, **variables}
    # XPolicyLab invokes 'conda' in a fresh Bash process (which has no shell functions).
    conda_paths = (env.get("CONDA_EXE"), shutil.which("conda", path=env["PATH"]),
                   Path(sys.prefix).parent.parent / "bin/conda", Path.home() / "miniconda3/bin/conda")
    conda = next((Path(p) for p in conda_paths if p and Path(p).is_file() and os.access(p, os.X_OK)), None)
    if conda is None:
        raise FileNotFoundError("未找到 Conda。请激活 RoboDojo 环境或将 CONDA_EXE 指向 conda 可执行文件。")
    if run_dir is None:
        runs_dir = project / "6_runs"
        runs_dir.mkdir(exist_ok=True)
        run_dir = Path(tempfile.mkdtemp(prefix=run_prefix, dir=runs_dir))
    output = run_dir / report_name
    env.update(
        PATH=f"{conda.parent}{os.pathsep}{env['PATH']}",
        PYTHONPATH=str(project / "2_harness"),
        EVAL_ENV_TYPE="sim",
        ROBODOJO_P0_REPORT=str(output),
        ROBODOJO_EVAL_GUI="1" if gui else "0",
    )
    with ExitStack() as cleanup:
        policy_prefix = "p0_bottle_" if task == "put_bottles_into_dustbin" else "p0_task_"
        policy = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix=policy_prefix, dir=policy_root)))
        for name in ("eval.sh", "setup_eval_env_client.sh", "setup_eval_policy_server.sh", "deploy.yml", "model.py"):
            shutil.copyfile(policy_root / "demo_policy" / name, policy / name)
        shutil.copyfile(deploy_file, policy / "deploy.py")
        env_cfg_name = "arx_x5"
        if enable_scene_queries or capture_depth or eval_layouts:
            import yaml

            config_dir = benchmark / "env_cfg"
            env_config = yaml.safe_load((config_dir / "arx_x5.yml").read_text(encoding="utf-8"))
            env_cfg_name = policy.name
            configs = {config_dir / f"{env_cfg_name}.yml": env_config}
            if eval_layouts:
                layout_root = benchmark / "Assets" / "Eval_Layout" / "RoboDojo"
                layout_dir = Path(cleanup.enter_context(tempfile.TemporaryDirectory(prefix="pickup_", dir=layout_root)))
                seed_dir = layout_dir / str(seed)
                seed_dir.mkdir()
                for source in eval_layouts:
                    (seed_dir / source.name).symlink_to(source.resolve(strict=True))
                # RoboDojo enumerates every layout in this directory, including
                # replacements after an unstable reset. Bound that queue here.
                env_config["config_name"] = layout_dir.name
            if enable_scene_queries:
                sim_dir = config_dir / "sim"
                source_sim = sim_dir / f"{env_config['config']['sim']}.yml"
                sim_config = yaml.safe_load(source_sim.read_text(encoding="utf-8"))
                env_config["config"]["sim"] = env_cfg_name
                sim_config["enable_scene_query_support"] = True
                configs[sim_dir / f"{env_cfg_name}.yml"] = sim_config
            if capture_depth:
                from pickup_capture import PICKUP_CAMERAS

                camera_dir = config_dir / "camera"
                source_camera = camera_dir / f"{env_config['config']['camera']}.yml"
                camera_config = yaml.safe_load(source_camera.read_text(encoding="utf-8"))
                env_config["config"]["camera"] = env_cfg_name
                env_config["observation"]["vision"]["depth"] = True
                for camera in PICKUP_CAMERAS:
                    camera_config["annotator"][f"cam_{camera}"]["distance_to_image_plane_capture"] = {
                        "type": "distance_to_image_plane", "device": "cpu",
                    }
                configs[camera_dir / f"{env_cfg_name}.yml"] = camera_config
            for path, config in configs.items():
                with path.open("x", encoding="utf-8") as config_file:
                    cleanup.callback(path.unlink, missing_ok=True)
                    yaml.safe_dump(config, config_file, sort_keys=False)

        command = [
            "bash", "scripts/robodojo.sh", "eval", "--policy-dir", str(policy), "--task", task,
            "--ckpt", "demo", "--env-cfg", env_cfg_name, "--action-type", "joint",
            "--policy-env", env.get("ROBODOJO_POLICY_ENV", "RoboDojoPolicy"),
            "--eval-env", env.get("ROBODOJO_SIM_ENV", "RoboDojo"), "--seed", str(seed),
            "--eval-num", str(len(eval_layouts) or 1),
        ]
        if quiet:
            run_with_log(command, benchmark, env, output)
        else:
            subprocess.run(command, cwd=benchmark, env=env, check=True)
    if not output.is_file():
        raise FileNotFoundError(f"仿真退出时没有生成报告: {output}")
    return output


def run_with_log(command, benchmark, env, output):
    log_path = output.with_name("simulator.log")
    print(f"[pickup] 仿真日志 {log_path}", flush=True)
    tail = deque(maxlen=25)
    with log_path.open("wb") as log, subprocess.Popen(
        command, cwd=benchmark, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    ) as process:
        for line in process.stdout:
            log.write(line)
            log.flush()
            tail.append(line)
            if b"[pickup]" in line:
                print(line.decode(errors="replace"), end="", flush=True)
        status = process.wait()

    if status or not output.is_file():
        print(f"[pickup] 仿真退出码 {status}，完整日志 {log_path}。末尾输出：", file=sys.stderr, flush=True)
        print(b"".join(tail).decode(errors="replace"), end="", file=sys.stderr, flush=True)
    if status:
        raise subprocess.CalledProcessError(status, command)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("left_arm", "right_arm"), default="right_arm")
    args = parser.parse_args()
    run_bottle_episode(
        __file__, run_prefix="robodojo_table_", report_name="table_alignment.json",
        variables={"ROBODOJO_TABLE_ARM": args.arm},
    )


if __name__ == "__main__":
    main()
