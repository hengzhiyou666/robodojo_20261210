#!/usr/bin/env bash
set -euo pipefail

task_name=stack_bowls
instruction=""
while [[ $# -gt 0 ]]; do
    case "$1" in
        --task|--instruction)
            if [[ $# -lt 2 || -z "$2" || "$2" == --* ]]; then
                printf '缺少 %s 的值\n' "$1" >&2
                exit 2
            fi
            if [[ "$1" == --task ]]; then
                task_name="$2"
            else
                instruction="$2"
            fi
            shift 2
            ;;
        -h|--help)
            echo '用法: bash capture_robodojo_rgbd.sh [--task RoboDojo任务名] [--instruction 测量指令]'
            exit 0
            ;;
        *)
            printf '未知参数 %s\n' "$1" >&2
            exit 2
            ;;
    esac
done

project_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
conda_exe="${CONDA_EXE:-}"
if [[ ! -x "$conda_exe" ]]; then
    conda_exe="$(type -P conda || true)"
fi
if [[ -z "$conda_exe" ]]; then
    conda_exe="$HOME/miniconda3/bin/conda"
fi
if [[ ! -x "$conda_exe" ]]; then
    echo '未找到 Conda。请激活 RoboDojo 环境或设置 CONDA_EXE。' >&2
    exit 1
fi
export PATH="$(dirname -- "$conda_exe"):$PATH"
sim_env="${ROBODOJO_SIM_ENV:-RoboDojo}"
policy_env="${ROBODOJO_POLICY_ENV:-RoboDojoPolicy}"
if [[ "$sim_env" = /* ]]; then
    sim_selector=(-p "$sim_env")
else
    sim_selector=(-n "$sim_env")
fi
benchmark_dir="$project_dir/3_benchmark/RoboDojo"
cd "$benchmark_dir"

mkdir -p -- "$project_dir/6_runs"
run_dir="$(mktemp -d "$project_dir/6_runs/robodojo_rgbd_XXXXXXXX")"
adapter_dir="$(mktemp -d "$PWD/XPolicyLab/policy/p0_rgbd_XXXXXXXX")"
config_name="$(basename -- "$adapter_dir")"
cleanup() {
    rm -f -- "$benchmark_dir/env_cfg/$config_name.yml" "$benchmark_dir/env_cfg/camera/$config_name.yml"
    rm -r -- "$adapter_dir"
}
trap cleanup EXIT

cp XPolicyLab/policy/demo_policy/{eval.sh,setup_eval_env_client.sh,setup_eval_policy_server.sh,deploy.yml} "$adapter_dir/"
printf '%s\n' 'from XPolicyLab.policy.demo_policy.model import Model' > "$adapter_dir/model.py"

env -u PYTHONPATH "$conda_exe" run --no-capture-output "${sim_selector[@]}" python - "$config_name" <<'PY'
import sys
from pathlib import Path

import yaml

name = sys.argv[1]
env_dir = Path("env_cfg")
env_cfg = yaml.safe_load((env_dir / "arx_x5.yml").read_text())
camera_dir = env_dir / "camera"
base_camera_name = env_cfg["config"]["camera"]
camera_cfg = yaml.safe_load((camera_dir / f"{base_camera_name}.yml").read_text())
camera_cfg["annotator"]["cam_head"]["distance_to_image_plane_capture"] = {
    "type": "distance_to_image_plane",
    "device": "cpu",
}
env_cfg["config"]["camera"] = name
env_cfg["observation"]["vision"]["depth"] = True
(camera_dir / f"{name}.yml").write_text(yaml.safe_dump(camera_cfg, sort_keys=False))
(env_dir / f"{name}.yml").write_text(yaml.safe_dump(env_cfg, sort_keys=False))
PY

cat > "$adapter_dir/deploy.py" <<'PY'
import os
from pathlib import Path

import numpy as np
from PIL import Image


def eval_one_episode(TASK_ENV, model_client):
    output = Path(os.environ["ROBODOJO_RGBD_OUTPUT"])
    obs = TASK_ENV.get_obs()
    frame = obs["vision"]["cam_head"]
    rgb = frame["color"]
    depth = frame["depth"]
    env_id = obs["env_idx"]
    manager = TASK_ENV.camera_manager
    camera_id = manager.camera_names[env_id].index("cam_head")
    camera = manager.cameras[env_id][camera_id]
    intrinsics = np.array(camera.get_intrinsics_matrix(device="cpu"), copy=True)
    world_to_camera = np.asarray(camera.get_view_matrix_ros(device="cpu"))
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.shape[:2] != depth.shape:
        raise ValueError(f"RGB 和深度尺寸不一致: {rgb.shape}, {depth.shape}")
    if intrinsics.shape != (3, 3) or world_to_camera.shape != (4, 4):
        raise ValueError(f"相机矩阵尺寸异常: {intrinsics.shape}, {world_to_camera.shape}")
    if not np.isfinite(intrinsics).all() or not np.isfinite(world_to_camera).all():
        raise ValueError("相机矩阵含非有限值")
    # Kit fits cam_head's vertical aperture to the raster aspect ratio.
    # The intrinsic matrix returned by Camera still uses the authored aperture.
    intrinsics[1, 1] = intrinsics[0, 0]
    valid = np.isfinite(depth) & (depth > 0)
    if not valid.any():
        raise ValueError("深度图没有有效像素")
    Image.fromarray(rgb).save(output / "cam_head.png")
    np.savez_compressed(
        output / "cam_head_rgbd.npz",
        depth_m=depth, intrinsic_matrix=intrinsics, world_to_camera_optical=world_to_camera,
    )
    print(f"[P0] 已保存同帧 RGB、深度和相机参数: {output}", flush=True)
    print(f"[P0] 深度图 {depth.shape}, 有效像素 {valid.mean():.1%}", flush=True)
PY

env -u PYTHONPATH EVAL_ENV_TYPE=sim \
    ROBODOJO_RGBD_OUTPUT="$run_dir" \
    bash scripts/robodojo.sh eval --policy-dir "$adapter_dir" \
    --task "$task_name" --ckpt demo --env-cfg "$config_name" --action-type joint \
    --policy-env "$policy_env" --eval-env "$sim_env" --eval-num 1

test -s "$run_dir/cam_head.png"
test -s "$run_dir/cam_head_rgbd.npz"
cd "$project_dir"
if [[ -n "$instruction" ]]; then
    env -u PYTHONPATH .venv-qwen-p0/bin/python 2_harness/find_object_demo.py \
        --rgbd "$run_dir/cam_head_rgbd.npz" --instruction "$instruction"
elif [[ "$task_name" == stack_bowls ]]; then
    env -u PYTHONPATH .venv-qwen-p0/bin/python 2_harness/find_object_demo.py \
        --image "$run_dir/cam_head.png" --instruction '找出桌上的白碗'
fi
