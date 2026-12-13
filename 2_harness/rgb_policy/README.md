# 三路 RGB 评测适配器

适配器仅用于双 X5 单环境的关节控制。多局测试按顺序运行，共用同一个模型实例，每局重置观测、历史、计划和保持指令。没有训练脚本，也不读取由任务名、布局、种子或测试结果决定的权重。启动器只把机器人配置、动作类型、运行环境和通信参数交给策略进程。

## 运行

在工程根目录，先按 [RGB 环境与模型说明](../rgb_agent/README.md) 准备 `.venv-qwen-p0`、`.venv-da3`、GraspGenX 及 `1_models` 中的本地模型。XPolicyLab 的新版服务器需要 websockets 14 以上。如果 Python 环境继承了仿真端旧版依赖，用下面的命令安装隔离副本。该路径只供模型服务进程使用。

```bash
uv pip install --python .venv-qwen-p0/bin/python --target 6_runs/rgb_ws_py311 --no-deps websockets==15.0.1
env PYTHONPATH="$PWD/6_runs/rgb_ws_py311" PYTHONNOUSERSITE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  .venv-qwen-p0/bin/python -B -m pytest -q -rs tests/test_rgb_bridge.py
```

接口测试使用合成观测与本地回环连接，覆盖 RGB 数组、由官方函数编码的图像、动作与回合重置。测试不启动仿真，也不评估学习模型的表现。以下命令运行正式客户端和本地仿真。工作目录中的启动器会临时部署适配器并复制官方启动脚本。

```bash
env -u PYTHONPATH "$HOME/miniconda3/envs/RoboDojo/bin/python" -u \
  2_harness/run_general_pickup_batch.py --start-layout 0 --count 30
```

## 数据边界与日志

- 客户端发送前和模型接收后都使用 [同一份字段白名单](observation.py)。仅传入当局官方详细描述、RGB、相机标定和机械臂本体状态。图像解码由 XPolicyLab 完成。缺少详细描述时明确报错。
- 每个控制步都通过官方客户端执行，并保留相机采集节奏。一次规划得到的动作块执行期间，策略不消费中间帧，客户端只在下一次决策前发送最新帧。模型停止后按 25 步一组保持姿态，实际步数和结束条件仍由官方环境控制。
- 启动器设置 `RGB_POLICY_RUN_DIR` 后，每次首次收到观测时写入单独的 `episode_0001/agent_trace.jsonl` 等文件。目录序号按首次收到观测递增，不代表布局编号。文件记录本局详细指令、模型请求、工具输出及下发的动作块。动作块可能因环境结束而未全部执行，后续重复保持块省略。完整回合成功情况以评测端单独的结果为准。策略不会读取任何旧日志。
- 本地 XPolicyLab 客户端每次调用默认限时 120 秒，模型侧的软时限不能打断已在运行的 CUDA 内核。取用的模拟器、模型、显存及配置均需在正式评测前单独核验。
