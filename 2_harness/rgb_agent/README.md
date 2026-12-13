# 三路 RGB 抓取实验

本目录是单环境双臂关节策略。两个 General Pickup 入口均使用这份策略。[正式接口](../rgb_policy/README.md)与本目录的独立测试台共用策略，评分在策略外完成。

## 输入和决策

[Agent Track 规则](https://robodojo-benchmark.com/leaderboard/agent-rule)第 2 节允许标准观测中的 RGB、机器人状态和相机内外参。第 3 节禁止根据 RoboDojo 布局上的本地或线上回放、分数及失败记录优化工具、提示词或筛选版本。第 6 节规定动作通过正式接口执行。这里的合成测试和组件对照使用独立生成的场景。

`policy.Agent` 提供单环境的 `reset()`、`update_obs(obs)`、`get_action()`。入口只接收当回合的 `extra_info.detailed_instruction`，三路彩色图像、可选标定和机器人本体状态。没有详细指令时停止。相机矩阵由 [calibration.py](perception/calibration.py) 转成米制光学坐标。若正式观测不提供矩阵，实验可使用公开传感器规格和安装参数结合当前末端位姿重建，假定安装位置固定。提交前还要核实实际评测端对公开标定配置的提供方式及使用许可。没有调用仿真深度、物体标签、碰撞场景、判分或重置接口。手腕视角不可见目标时允许只用可靠视角的掩码；深度估计要求至少两路有基线的已标定同步 RGB。

```mermaid
flowchart TD
  A[本回合详细指令和标准观测] --> B[Qwen 选择一项工具和参数]
  B --> C[Harness 校验请求及当前帧的依赖]
  C --> D{请求类型}
  D --> E[观察、分割、测量或生成抓姿]
  D --> F[检查机械臂运动并返回一次性计划]
  D --> G[移动机械臂或控制夹爪]
  E --> H[本回合结果和耗时]
  F --> H
  G --> I[输出关节指令，接收新观测]
  I --> H
  H --> B
```

[工具定义和控制循环](policy.py)共八个工具。工具的可用性由输入、计划和当前机械臂状态决定。工具名、参数和结果保留在每一轮日志中。没有预排任务动作，也没有按目标类别或名称查找尺寸、坐标、流程的分支。模型报告完成、手腕位移、指令发出都不能代替目标真实抬升。

| 工具 | 实现与限制 |
|---|---|
| observe | 提供本帧选定相机的 RGB 和本体状态 |
| find_object | SAM3 独立实例分割，返回本帧编号、框和分数 |
| measure_object | DA3-BASE 估计光轴深度，SIFT 或 ORB 三角化检查尺度，双向重投影关联掩码，反投影目标及背景点云 |
| generate_grasp_pose | GraspGenX 的 GraspMoE 从目标生成候选。用 X5 张开夹爪各凸部件从预抓取到抓取的扫掠体统计背景占用体素，按模型分数减风险排序。不可见区域仍可能碰撞 |
| plan_and_check | 根据公开 X5 运动学参数做解析逆解、关节限位、自碰撞、另一臂和场景点云检查。可选单臂或自动比较两臂。按风险排序检查全部可用候选，找到首条通过轨迹即停止，返回首个通过完整检查的计划。短距离同方向采用直线跟踪，必要时做关节空间绕障。新实验使用 CPU 运动规划，Qwen、SAM3、DA3、GraspGenX 均在 CUDA 上推理 |
| move_arm | 仅消费同一观测中通过校验的一次性计划，输出 25 Hz 双臂关节指令，保持夹爪命令 |
| control_gripper | 插值开合指令。上次指令不等于实测夹持力或夹持成功 |
| verify_grasp | 根据新观测与参考帧的外观、表面位移和手臂正运动学复核随动。遮挡、混淆、证据不足时返回不确定 |

`plan_and_check` 的相对移动入参采用厘米。自由移动 `free` 使用指定手腕位移。最小行程 `carry` 要求夹爪没有全开，在任意请求方向增加 5% 跟踪余量，最多 5 毫米，重新检查整段轨迹。需严格定位时用 `free`。估计深度存在局部偏差。机器人网格投影和临近机械臂的稀疏点去噪会漏掉薄障碍，碰撞球不能完全代表真实几何，规划尚未完整建模随手运动的载荷，只用于仿真。环境回传新观测时，上一帧检测、点云、抓姿和计划失效。当前输入包含尚未执行的计划、最近一次手臂动作对应的关节误差，以及每只夹爪的上次命令。已显示的同一帧视角不再列入可选项。后续仍由模型自主决定行动。

[解码选项](choices.py)根据本帧真实输入动态构建。Qwen 在允许的单词和参数选项上按 logits 选择，目标短语与平移量由模型另行填写。测试替代模型允许单条 JSON 或完整的单个代码块。说明文字后紧跟一个完整代码块时，只允许非执行类请求。移动、开合和结束不能带解释。多条请求、重复字段、非有限数值均会被拒绝。每个步骤的完整原始结果写在本地轨迹中。候选姿态由规划器检查，模型只接收候选数量、风险汇总和可用状态。

## 独立复现

在项目根目录运行。依赖主项目的 Qwen、SAM3、GraspGenX 环境和公开 X5 机器人文件，另按 [DA3 环境说明](perception/DEPTH.md) 准备深度模型。PyBullet 只用于独立评测。所有输出目录需为新路径或使用未创建过的默认目录。不要把测试台模块打包进提交策略。

```bash
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 .venv-qwen-p0/bin/python -B -m pytest -q tests/test_rgb*.py
env -u PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 TEST_DA3_GPU=1 .venv-da3/bin/python -B -m pytest -q tests/test_rgb_depth.py

export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1
python3 2_harness/rgb_agent/bench/render.py
PYTHONPATH=2_harness .venv-qwen-p0/bin/python -B -u -m rgb_agent.bench.smoke \
  --input 6_runs/rgb_scene_test/views.npz --out "6_runs/pose_$(date +%s)" \
  --instruction 'Find the red cube and report a candidate gripper pose for it. Do not move the robot.'

uv pip install --python .venv-qwen-p0/bin/python --target 6_runs/rgb_bullet_py311 --no-deps pybullet==3.2.7
export PYTHONPATH="$PWD/2_harness:$PWD/6_runs/rgb_bullet_py311"
.venv-qwen-p0/bin/python -B -u -m rgb_agent.bench.agent_lift \
  --out "6_runs/paired_$(date +%s)" --seeds 34 35 36 37 38 39 40 41 42 43 --turns 20 --metric
```

完整实验默认使用独立 PyBullet 双臂、头部相机、两台由 FK 更新的手腕相机和随机物体。使用 --fixed-cameras 可单独复现旧版固定三机位。每个种子重建两次，核对首次观测哈希。对照组保留风险信息但只按置信度排序，另一组将背景风险纳入排序。两组运动规划均使用可见点云。独立观察端在最后命令后再模拟 13 个控制周期，按这段时间物体最低抬升是否达到 10 厘米记分。另记 Qwen 是否主动结束，模型报告与高度分开。评分数据从不回流到控制器。

夹爪组件实验的输入为独立生成的可见点云和理想目标掩码。48 组共用同批候选，固定方向的三轴平台测试夹爪。要求最后 0.25 秒持续双侧接触且抬升至少 8 厘米，与完整实验不同。首次运行使用空的 `6_runs/paired_grasps_test` 路径，已有结果可在两条命令末尾添加 `--verify` 作离线核验。

```bash
PYTHONPATH=2_harness 5_references/GraspGenX/.venv/bin/python -B -m rgb_agent.bench.paired_grasps
PYTHONPATH=2_harness:6_runs/rgb_bullet_py311 .venv-qwen-p0/bin/python -B -m rgb_agent.bench.paired_lift
```

单环境客户端契约测试使用公开 XPolicyLab 的 eval_one_episode，在合成观测上验证关节动作的键、形状、刷新和重置。测试使用本地模拟模型，不涉及正式布局或网络服务。本实验尚未在正式评测端验证。正式提交还需冻结版本、验证官方客户端集成并按公开规则披露开发和评测日志。不要以本地调试分数或线上榜单反馈选择提交版本。
