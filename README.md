# 双臂 X5 的三相机 RGB 抓取

本分支使用 Qwen3.5-4B 选择工具，面向 RoboDojo 的单环境关节接口。旧调试用的仿真深度、场景射线查询、真实目标位姿和内部判分读取已经移出策略。八个工具的原理及限制见 [工具说明](2_harness/rgb_agent/README.md)。模型权重和第三方仿真资产需单独获取。

## 从空目录复现

需要 Linux、CUDA 显卡、Miniconda、Git、curl 和 uv。本地开发设备为 32 GiB 版本 RTX 4080 SUPER，未测试较小显存。

1. 按 [仿真器与固定资产版本](setup/README-simulator.md) 安装 RoboDojo 和 X5 资产。激活 RoboDojo 环境并回到工程根目录。无界面时可以跳过 GUI 补丁。
2. 阅读 [SAM3 的访问要求](https://huggingface.co/facebook/sam3)，获得授权并通过 Hugging Face 登录。执行下面命令安装 Qwen、SAM3、GraspGenX、X5 夹爪和独立测试依赖。模型文件按清单校验。
3. 按 [DA3-BASE 安装和标定说明](2_harness/rgb_agent/perception/DEPTH.md) 的重建环境部分安装深度模型和代码。不要跳过这一步。

```bash
conda activate RoboDojo
unset PYTHONPATH
bash setup/setup_perception.sh
bash setup/setup_graspgenx.sh
mkdir -p 6_runs
uv pip install --python .venv-qwen-p0/bin/python --target 6_runs/rgb_ws_py311 --no-deps websockets==15.0.1
uv pip install --python .venv-qwen-p0/bin/python --target 6_runs/rgb_bullet_py311 --no-deps pybullet==3.2.7
uv pip install --python .venv-qwen-p0/bin/python pytest
```

## 评测

```bash
conda activate RoboDojo
env -u PYTHONPATH python -u 2_harness/run_general_pickup_batch.py --start-layout 0 --count 30 --headless --dry-run
env -u PYTHONPATH python -u 2_harness/run_general_pickup_batch.py --start-layout 0 --count 30 --headless
```

单局入口为 `2_harness/run_general_pickup.py`。默认批量使用布局组 1，单局默认组 0。逐轮日志与配置哈希保存在 `6_runs/rgb_pickup_*/`，仿真日志为 `simulator.log`，评分来自官方结果文件，见 `summary.json`。返回码 0 表示全通过，1 包括已完成但有失败的回合，2 表示启动或汇总异常。展示模式使用 Isaac Sim 的原生视口，策略从不控制视口或物理引擎。

[客户端和服务端](2_harness/rgb_policy/README.md) 双向限制观测字段。只传入当轮官方详细指令、RGB、相机矩阵和本体状态。仿真端关闭两个深度开关，策略端通过多目 RGB 估计深度。评测端能看到完整场景和得分，这些信息不能传给模型或工具。请勿把独立测试的 bench 目录当作评测策略打包。

## 独立测试与开发

```bash
export PYTHONPATH="$PWD/6_runs/rgb_ws_py311:$PWD/6_runs/rgb_bullet_py311:$PWD/2_harness"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1
.venv-qwen-p0/bin/python -B -m pytest -q tests
env -u PYTHONPATH TEST_DA3_GPU=1 .venv-da3/bin/python -B -m pytest -q tests/test_rgb_depth.py
.venv-qwen-p0/bin/python -B -u -m rgb_agent.bench.agent_lift \
    --out "6_runs/independent_$(date +%s)" --seeds 34 35 36 37 38 39 40 41 42 43 \
    --turns 20 --metric --ranked-only --fixed-cameras
```

该对照使用独立 PyBullet 场景、固定三机位，去掉 `--fixed-cameras` 可验证随动手腕。每个场景要求最后 13 个 25 Hz 控制周期内目标始终抬高至少 10 cm。与前一版独立 RGB 原型使用相同的 10 个初始观测，物理通过由 0 局增至 7 局，总耗时由 234.98 秒降至 137.12 秒。只覆盖独立小样本，不等于官方成绩。运行结果受 CUDA 和数值误差影响。策略没有按物体名称设置尺寸或专用程序。

[训练与提交前验收建议](0_docs/training_readiness.md)列出各工具独立评测口径。遵循 [Agent Track 规则](https://robodojo-benchmark.com/leaderboard/agent-rule)，不得利用 RoboDojo 本地或线上布局回放、评分和日志进行策略调整或选版。本项目尚未接受官方合规审核。
