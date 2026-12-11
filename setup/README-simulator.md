# General Pickup 仿真环境

下面的命令用于新的 Linux x86-64 工作目录。从本项目根目录打开 Bash，在同一个终端依次执行。已运行过的配置为 Ubuntu 22.04、NVIDIA RTX 4080 SUPER 32 GB、驱动 580.178.04、Miniconda 和 Python 3.11。打开可视化窗口需要桌面会话。仿真资产单独占用约 39 GiB，Python 环境、模型和安装缓存还需额外空间。

## 获取与本项目配套的 RoboDojo

```bash
project_root="$PWD"
benchmark="$project_root/3_benchmark/RoboDojo"
mkdir -p "$project_root/3_benchmark" "$project_root/6_runs"
git clone --no-checkout https://github.com/RoboDojo-Benchmark/RoboDojo.git "$benchmark"
git -C "$benchmark" checkout --detach a2bf7a7e640eea2d9df9e8d8b967c809d079ad13
git -C "$benchmark" submodule update --init --depth 1 --jobs 3
git -C "$benchmark" apply --check "$project_root/setup/patches/robodojo-general-pickup.patch"
git -C "$benchmark" apply "$project_root/setup/patches/robodojo-general-pickup.patch"
git -C "$benchmark" submodule status
```

| 子模块 | 应看到的 Git 提交 |
| --- | --- |
| XPolicyLab | `e17e8b0934d193374a1aa16d90c9f0c64ca46d2e` |
| third_party/IsaacLab | `afca7b09d60d8beb9c1cb28b43066499940b969b` |
| third_party/curobo | `d17b54ce32cba095c0b000c4c58777075d11de0e` |

补丁让评测配置可以启用 PhysX 场景查询和 Isaac Sim GUI，分别用于射线/碰撞复核和实时预览。本项目的任务得分来自该提交的 RoboDojo 评分器。[RoboDojo 源码](https://github.com/RoboDojo-Benchmark/RoboDojo/tree/a2bf7a7e640eea2d9df9e8d8b967c809d079ad13)

## 安装仿真与策略服务进程

先安装 Miniconda，使 `conda info --base` 能在当前终端输出安装位置。检查 `nvidia-smi` 能列出 RTX 显卡。Ubuntu 的基础工具可用以下命令安装。

```bash
sudo apt-get update
sudo apt-get install -y build-essential cmake ninja-build ffmpeg libxt6 libgl1 libvulkan1
source "$(conda info --base)/etc/profile.d/conda.sh"
unset PYTHONPATH
conda create -y -n RoboDojo python=3.11
conda activate RoboDojo
export PYTHONNOUSERSITE=1
python -m pip install -r "$benchmark/scripts/requirements.txt" \
  huggingface-hub==0.36.2 open3d==0.20.0 transforms3d==0.4.2 ffmpeg==1.4 msgpack-numpy==0.4.8 \
  numpy==1.26.0 scipy==1.15.3 opencv-python-headless==4.11.0.86 \
  matplotlib==3.10.3 pillow==11.3.0 scikit-learn==1.9.1
```

此处从上游安装脚本的 `isaacsim` 步骤开始。这样沿用已检出的子模块，跳过全量安装中的 `git submodule update --remote`。以下约束来自本项目运行环境，可减少 cuRobo 安装时的依赖版本回溯。首次运行 Isaac Sim 时请阅读并按提示处理 NVIDIA 许可。

```bash
cd "$benchmark"
sim_constraints="$(mktemp)"
cat > "$sim_constraints" <<'PINS'
viser==0.2.11
tyro==0.9.17
typeguard==4.4.2
plyfile==1.1.3
yourdfpy==0.0.60
numpy-quaternion==2024.0.13
cuda-core==1.3.1
cuda-bindings==12.9.11
PINS
PIP_CONSTRAINT="$sim_constraints" ISAACLAB_RL_FRAMEWORK=none bash scripts/install.sh --from isaacsim
```

安装后核对 CUDA 版 PyTorch、Isaac Sim 和 cuRobo。上游脚本会分阶段安装 IsaacLab 并恢复 Isaac Sim 的运行时依赖。本机使用 PyTorch `2.7.0+cu128`、Isaac Sim `5.1.0.0`、IsaacLab `0.54.3` 和 Warp `1.11.0`。

```bash
python - <<'PY'
from importlib.metadata import version
import torch
from curobo.motion_planner import MotionPlanner
for name in ("torch", "isaacsim", "isaaclab", "warp-lang"):
    print(name, version(name))
assert torch.cuda.is_available(), "当前仿真环境无法使用 CUDA"
print(torch.cuda.get_device_name(0))
PY
conda create -y -n RoboDojoPolicy python=3.11
conda run -n RoboDojoPolicy python -m pip install \
  numpy==1.26.0 opencv-python-headless==4.11.0.86 websockets==15.0.1 \
  h5py==3.16.0 pydantic==2.14.4 msgpack==1.2.4 msgpack-numpy==0.4.8 PyYAML==6.0.4 \
  -e "$benchmark/XPolicyLab"
```

`RoboDojoPolicy` 运行 XPolicyLab 的 WebSocket 服务，Qwen、SAM3 和 GraspGenX 的安装见项目首页。

## 下载固定版本的场景资产

从 Hugging Face 拉取固定提交里的 `Assets/**`。这个路径会同时包含 X5 机械臂、任务物体、布局、场景材质和相机。下载中断后可以重跑同一条命令。[资产快照](https://huggingface.co/datasets/RoboDojo-Benchmark/RoboDojo/tree/7289160159f99f9a65d3dc56921b053e14676326/Assets)

```bash
cd "$benchmark"
conda activate RoboDojo
python -m pip install huggingface_hub==0.36.2
hf download RoboDojo-Benchmark/RoboDojo --repo-type dataset \
  --revision 7289160159f99f9a65d3dc56921b053e14676326 --include 'Assets/**' \
  --local-dir "$benchmark/.cache/robodojo-snapshot"
ln -sT .cache/robodojo-snapshot/Assets Assets
sha256sum --check <<'HASHES'
76d8bc49dcc99b9711a043ceb2b73b4cd695ba2835a7d87ea397669bf8176814  Assets/ASSET_VERSION.json
7d8ff4adb75e08ac7c7bdb0f8a0429cd7fedd6c9138a074d9f143c0fb8761ddd  Assets/Eval_Layout/RoboDojo/arx_x5/0/general_pickup_0.json
HASHES
python utils/update_embodiment_config_path.py
bash scripts/robodojo.sh doctor --task general_pickup --skip-policy
cd "$project_root"
```

本次配套资产的 `ASSET_VERSION.json` 为 `2026.12.01`。移动工程后，在 RoboDojo 目录重新执行 `python utils/update_embodiment_config_path.py`，它会把本机路径写入 cuRobo 机器人配置。完成项目首页的模型准备后，按首页命令启动 `2_harness/run_general_pickup.py`。
