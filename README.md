# 2_robodojo_20261210

用 Qwen3.5-4B、SAM3、GraspGenX 和 cuRobo 在 RoboDojo 仿真中完成 **General Pickup**。默认运行 ARX X5、布局 0、一个回合。该布局的指令是 `Pick up the mint green scissors by 10 cm.`

当前使用方案 A，同步采集头部和两路腕部相机，按需主动补看。Qwen 每轮选择一个工具并填写参数。Harness 校验参数，执行工具，把结果交还给 Qwen。七个工具的定义见[工具注册表](2_harness/tools/registry.py)，交互过程见[工具循环](2_harness/agent/tool_loop.py)。

| 工具 | 在本项目中做什么 |
| --- | --- |
| `observe` | 同步采集头部及左右腕的 RGB、深度和当前标定参数。Qwen 选择主画面 |
| `find_object` | SAM3 分别处理各路原图，利用深度关联不同视角中的同一目标，保留各自的掩码和检测框 |
| `measure_object` | 将匹配的点云转换到世界坐标系后融合，报告参与测量的相机和有效点数 |
| `generate_grasp_pose` | GraspGenX 提供候选。Harness 复核桌面间隙及双臂可达性。薄件偏好窄且靠近轮廓中心的抓姿，较高物体优先考虑观察到双侧支撑的中段 |
| `check_motion` | 用 cuRobo 和当前场景碰撞模型检查腕部观察、预抓取、接近或持物抬升轨迹 |
| `move_arm` | 执行 Qwen 指定的已检查轨迹段。观察动作保持张爪，抬升后检查实际高度 |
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

### 单独复测奖杯和腕部补看

第 1 组布局 8 对应十轮测试中的第 9 轮。只加载这一份官方布局，保持物体原始位置。

```bash
env -u PYTHONPATH conda run --no-capture-output -n RoboDojo \
  python -u 2_harness/run_general_pickup.py --seed 1 --layout 8
```

`observe` 的 `camera` 可选 `head`、`left_wrist`、`right_wrist`，只改变主画面。每次采集使用同一物理步的所有可用 RGB-D 图像。腕部缺少标定或深度时，日志会说明跳过了哪个机位。两个机位的实例归属有歧义时保留独立编号。融合使用 3 mm 体素，生成抓姿前逐相机从真实光心做本地 PhysX 射线复核。

若只有头部看到目标，Qwen 可在测量后选择 `check_motion` 的 `inspect` 阶段，提供 `arm` 和 `object_id`。Harness 按腕部标定尝试从侧面看向物体中段，检查关节、桌面和场景碰撞。只有 Qwen 再选择 `move_arm` 执行该计划的 `inspect` 段才会移动。移动后需重新观测、识别、测量，再使用新编号生成抓姿。能投影进画幅的观察位仍可能有遮挡，能否补到有效点以本次测量为准。

每次采集在当前回合的 `observations/obs_*/` 保存各路 `cam_*.png` 及 `cam_*_rgbd.npz`。多路可用时，`views.png` 是 Qwen 看到的拼图，`find_*/detections.png` 是有检测时的标注图。查看 `measurements/obj_*/target_cloud.json` 的 `views` 可确认哪些相机补到了点，`pickup.json` 中的 `grasp_views` 记录最近一批抓姿实际采用的相机。抓取结果以 RoboDojo 判分为准。

### 连续测试十轮

```bash
env -u PYTHONPATH conda run --no-capture-output -n RoboDojo \
  python -u 2_harness/run_general_pickup_batch.py
```

同一窗口依次加载官方第 1 组的布局 0 至 9，目标类别和起始 XY 位置各不相同。Qwen 每轮从通过双端点逆解检查的机械臂与抓姿组合中选择，再请求检查整段轨迹。终端显示回合编号、工具请求、工具结果和耗时。单轮抓取失败后自动进入下一轮。安装资产后可在命令末尾加 `--list` 预览目标和坐标，无需运行仿真。加 `--headless` 可在无窗口模式下运行十轮。

批次输出位于 `6_runs/robodojo_pickup_batch_*/`。每轮的 `round_XX/pickup.json` 和 `tool_trace.jsonl` 单独保存，开始运动的回合会录制 `cam_head.mp4`。最终的 `summary.json` 列出每轮的结果、实际运动的机械臂和实测最低抬升高度。仿真在策略开始前跳过的布局会标为无回合报告。如果有回合未通过或缺少报告，程序写完汇总并以状态码 1 退出。

2026-12-11 本机的头部单视角版本完成一次十轮实测，**通过 5/10**。右臂抓起耳机、鼠标和打蛋器，左臂抓起充电宝和海螺。通过回合在保持期间的最低抬升为 114.9–121.5 mm。2026-12-12 的多视角方案 A 在相同首批通过 8/10，扩测通过 10/20，优化前合计 18/30。详见[逐局复盘](0_docs/general_pickup_a_20261212.md)。新版成功率仍需实测。

### 复测与诊断

在仓库根目录执行。第一条跑完整 30 局，第二条只回归当时失败的 12 局。两条任选一条，默认显示仿真窗口。批次内按布局编号升序加载原始布局，保留目标与障碍物的位置。

```bash
env -u PYTHONPATH conda run --no-capture-output -n RoboDojo python -u 2_harness/run_general_pickup_batch.py --start-layout 0 --count 30
env -u PYTHONPATH conda run --no-capture-output -n RoboDojo python -u 2_harness/run_general_pickup_batch.py --layouts 1,5,12,13,14,18,21,22,23,24,25,28
```

把下面的目录换成终端打印的实际批次目录。可传多个布局互不重叠的批次。加 `--json` 输出结构化数据。

```bash
python3 2_harness/review_general_pickup.py 6_runs/robodojo_pickup_batch_XXXX
```

- 每局最多 36 轮。同步观测和成功执行的分割在相同物理步按查询复用，连续 5 次只读取缓存且任务未通过时停止该局。去除颜色后仍然全图漏检时，每帧最多做一轮分区补检。
- `pickup.json` 的 `endpoint_checks` 记录张开夹指的预抓与抓取端点检查，`planning_attempts` 记录真实规划、碰撞对象和求解信息。夹指整盒命中时，再用覆盖真实凸包的 16 个分段盒复核。预抓轨迹优化失败且有有效逆解时，最多重试两个不同关节解，仍需通过原有路径检查。
- 首次抬升的目标是 115 mm。保持期间最低高度在 75–100 mm、上下波动不超过 5 mm 时，Qwen 可申请一次新抬升计划，只补到 115 mm，最多补 40 mm。所有抬升仍需逐段检查、执行和验收，结果保存在 `lift_history`。工具不会自行移动机械臂。

## 验收和输出

成功时终端输出 `PASS · General Pickup`。检查新生成的 `6_runs/robodojo_pickup_*/pickup.json`，其中 `passed` 和 `robodojo_success` 应为 `true`，`minimum_hold_rise_m` 应大于 `0.10`。同目录的 `tool_trace.jsonl` 记录每轮请求、返回值和耗时，`cam_head.mp4` 保存实际相机回放，`simulator.log` 保存完整仿真日志。

头部单视角版本在默认剪刀布局连续两次通过，两次保持期间最低抬升均约 **115.0 mm**。候选编号和 Qwen 轮数会随采样与运行环境变化，复验以物体高度和本回合判分为准。

## 快速检查核心逻辑

可在普通 Python 3.11 环境中验证工具协议、多视角匹配与融合、腕部观察机位、抓姿排序、左右臂可达性筛选和抬升终点。这些自检可以在下载模型和启动 Isaac Sim 前运行。

```bash
python -m pip install numpy==1.26.0 scipy==1.15.3 Pillow==11.3.0 PyYAML==6.0.2
python -m unittest discover -s tests -v
```
