# 2_robodojo_20261210

用 Qwen3.5-4B、SAM3、GraspGenX 和 cuRobo 在 RoboDojo 仿真中完成 **General Pickup**。默认运行 ARX X5、布局 0、一个回合。该布局的指令是 `Pick up the mint green scissors by 10 cm.`

Qwen 每轮选择一个工具并填写参数。Harness 校验参数，执行工具，把结果交还给 Qwen。七个工具的定义见[工具注册表](2_harness/tools/registry.py)，交互过程见[工具循环](2_harness/agent/tool_loop.py)。

| 工具 | 在本项目中做什么 |
| --- | --- |
| `observe` | 从头部相机采集同一帧的 RGB、深度和标定参数 |
| `find_object` | SAM3 按名称和颜色提示生成实例掩码、编号和检测框 |
| `measure_object` | 用实例掩码与深度恢复世界坐标系下的目标点云 |
| `generate_grasp_pose` | GraspGenX 生成并评分，Harness 复核桌面间隙，并根据薄物体的局部宽度和可见轮廓中心给出推荐 |
| `check_motion` | 用 cuRobo 和本地场景碰撞查询检查预抓取、接近或持物抬升轨迹 |
| `move_arm` | 执行 Qwen 指定的已检查轨迹段，抬升后检查物体的实际高度 |
| `control_gripper` | 张开或闭合指定机械臂的夹爪 |

## 从新机器复现

验证机器使用 Ubuntu 22.04 x86-64、RTX 4080 SUPER（32 GB 显存）、NVIDIA 驱动 580.178.04 和 Python 3.11。完整仿真需要兼容的 NVIDIA GPU。场景资产约 39 GiB，另需为模型、Python 环境和安装缓存预留空间。

**1. 克隆本项目。**

```bash
git clone https://github.com/hengzhiyou666/robodojo_20261210.git
cd robodojo_20261210
```

**2. 安装仿真和资产。** 按[仿真安装说明](setup/README-simulator.md)依次安装固定提交的 RoboDojo、三个子模块、`RoboDojo` 和 `RoboDojoPolicy` 两个 Conda 环境、固定版本的 Assets，并运行 `doctor`。说明内的补丁用于开启场景查询和切换 GUI。本地 Harness 使用仿真几何进行目标复核、碰撞检查和结果验收。

**3. 准备模型。** SAM3 的首次下载需要先取得模型访问权限。可在第 2 步建好的 `RoboDojo` 环境中运行 `hf auth login`，登录获准的 Hugging Face 账号。随后在本仓库根目录执行以下命令。[SAM3 访问申请](https://huggingface.co/facebook/sam3)

```bash
source "$(conda info --base)/etc/profile.d/conda.sh"
conda activate RoboDojo
unset PYTHONPATH
bash setup/setup_perception.sh
GRASPGENX_PYTHON="$(command -v python)" bash setup/setup_graspgenx.sh
```

感知脚本安装 `.venv-qwen-p0` 并校验 Qwen3.5-4B、SAM3 权重与配置。抓姿脚本安装独立的 GraspGenX 环境、生成器、判别器和 ARX X5 夹爪描述。两个脚本使用的版本均在仓库内锁定。

**4. 运行一次带界面的评测。**

```bash
env -u PYTHONPATH conda run --no-capture-output -n RoboDojo \
  python -u 2_harness/run_general_pickup.py
```

桌面会话下会打开 Isaac Sim 并显示头部相机。无界面运行时在命令末尾加 `--headless`，同样保存视频。终端逐轮显示 Qwen 选中的工具、模型耗时、Harness 执行结果和工具耗时。

## 验收和输出

成功时终端输出 `PASS · General Pickup`。检查新生成的 `6_runs/robodojo_pickup_*/pickup.json`，其中 `passed` 和 `robodojo_success` 应为 `true`，`minimum_hold_rise_m` 应大于 `0.10`。同目录的 `tool_trace.jsonl` 记录每轮请求、返回值和耗时，`cam_head.mp4` 保存实际相机回放，`simulator.log` 保存完整仿真日志。

本机在这一布局连续两次通过，两次保持期间最低抬升均约 **115.0 mm**。候选编号和 Qwen 轮数会随采样与运行环境变化，复验以物体高度和本回合判分为准。

## 快速检查核心逻辑

只验证工具协议、薄物体抓姿排序和抬升终点时，可在普通 Python 3.11 环境中运行以下自检，无需下载模型或启动 Isaac Sim。

```bash
python -m pip install numpy==1.26.0 scipy==1.15.3 Pillow==11.3.0 PyYAML==6.0.2
python -m unittest discover -s tests -v
```
