# FailureVLA

面向机器人操作的数据处理与动作执行研究。

配套工程：[unitree-g1d-grasp](https://github.com/1720d8eaff/unitree-g1d-grasp) 提供 AnyGrasp、MoveIt 和机器人执行链路；

## 数据

首批公开 70 段轨迹，共 43,187 帧，约 1,438 秒，来自 G1-D 左臂与 RH56H1 六指手的抓取示教。相机数据体积较大，不便于传输，本仓库公开轨迹数据。文件位于 `data/traj/`，HDF5 中包括：

| 字段 | 形状 | 含义 |
| --- | --- | --- |
| `t` | T | 相对时间，秒 |
| `joints` | T × 7 | 左臂关节位置，弧度 |
| `fingers` | T × 6 | 手指位置，设备原始量纲 |
| `eef_left` | T × 10 | 左侧末端位置、旋转矩阵前两列和归一化手部开合度 |
| `eef_right` | T × 10 | 右侧占位通道 |
| `instruction` | 标量 | 任务指令 |

轨迹中的末端状态由关节正运动学计算；手部开合度由六指位置的均值换算。数据保留原始时间戳，使用时请以 `t` 为准。

## 整机结果

在真实推理与真实执行链上对比同步、朴素异步与状态对齐异步三种调度：

| 指标 | 结果 |
| --- | --- |
| 推理导致的平均阻塞 | 约 175 ms → 58 ms |
| 连续任务平均时长 | 约 30.7 s → 26.2 s |
| 动态目标扰动任务成功率 | 约 48% → 64% |

对应整机日志未随本仓库发布。`artifacts/replay/` 只保留 30 Hz 回放测量（40 ms 延迟由人工注入），字段范围见该目录说明，不能用于反算上表。

## 安装和数据检查

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m failurevla.inspect
python -m unittest discover -s tests
```

检查程序验证每条轨迹的字段形状、有限值和时间顺序，并汇总帧数及时间。Windows 可用 `.venv\Scripts\activate`。

## 状态历史预测基线

```bash
python -m failurevla.train --data data/traj --history 4 --stride 5 --epochs 10 --seed 42 --output runs/baseline
```

程序以连续状态历史预测下一帧的关节及手指位置增量。手指数值按 2000 缩放；输入归一化参数仅由训练集计算。数据按整条轨迹划分训练集和测试集，输出模型、划分清单、预测误差及零增量基线误差到 `runs/baseline/`。这是一项轨迹预测基线，误差指标不等同于机器人任务成功率。

## 异步动作缓冲

`failurevla.action_buffer.ActionBuffer` 接收带请求序号、观测时间和观测状态的动作块。它根据时间差与状态偏差筛选结果，并拒绝晚到的旧请求；通过 `pop()` 消费动作。时间应来自同一单调时钟，状态误差阈值应按状态单位和实际控制系统设置；`max_state_error` 是**各状态分量绝对偏差的最大值（L∞）**，与 `unitree-g1d-grasp` 的 `vla/action_buffer.py` 同义，不是欧氏范数。该组件不直接控制机器人；连接实际系统时需由调用方处理动作尺度、限位、碰撞检查和紧急停止。

```python
from failurevla.action_buffer import ActionBuffer

buffer = ActionBuffer(max_age_s=0.2, max_state_error=0.1)
buffer.replace(1, 10.0, 10.1, [0.0, 0.0], [0.01, 0.0], [[0.1, 0.2]])
action = buffer.pop()
```

## Real-Time Chunking（2026-12-22 新增）

`failurevla/rtc.py` 按 [Real-Time Execution of Action Chunking Flow Policies](https://arxiv.org/abs/2506.07339) 实现 Flow Matching 策略的实时动作分块：

- `sample_chunk`：采样时用引导修补（guided inpainting）让新动作块延续旧动作块尚未执行的部分；推理期间必然执行的前缀权重为 1，其后按软掩码衰减到 0。
- `RTCController`：后台推理、按实测延迟估计下一次延迟，并在动作块切换时保持时间对齐。
- `request_replan` 与 `soft_scale_from_failure`：本仓库的扩展，检测到失败或目标变化时降低软引导权重并提前重规划，已承诺执行的前缀不变。
- `from_noise_time_velocity`：转换 LeRobot / SmolVLA 相反的时间方向。

```bash
python -m unittest discover -s tests -p "test_rtc.py"
```

范围说明：测试使用解析速度场和可控延迟，核对公式、跨块连续性与时序；没有加载 SmolVLA 权重，也没有真机评测。上文「整机结果」对比的是同步、朴素异步与状态对齐异步，不是用本模块测得的。

## 策略、恢复与评测接口

### 本地可复现链路

`python -m failurevla.smoke` 生成带 `synthetic_fixture` 来源的程序化标注轨迹，按 episode 生成训练/验证/测试窗口，训练两轮并对测试窗口计算分类混淆矩阵、进度误差和动作误差。输出在 `artifacts/synthetic_smoke/`；真实执行的摘要已保留。

真实轨迹标注：先运行 `python -m failurevla.annotate export --data data/traj --output annotations.csv`，逐帧填写 failure（见 `representation.FAILURES`）、progress 和 stage，再运行 `python -m failurevla.annotate import --csv annotations.csv --output annotations.jsonl`。空标签会被拒绝，不会从仅有的关节数据猜测视觉失败。`python -m failurevla.labeled_data --data data/traj --annotations annotations.jsonl --output prepared` 按 episode 分割并保留输入哈希；其基础动作是上一帧增量外推。

`python -m failurevla.heldout --checkpoint MODEL.pt --data prepared/test.npz --output metrics.json` 计算独立测试窗口误差。训练仍使用 `train_failure_aware`；数据必须使用相同动作尺度。`data.load_episode` 保留右臂原始通道并额外返回 `eef_right_available`，全零通道不会被当作有右臂观测信号。

`python -m failurevla.replay_runtime --episode data/traj/FILE.h5` 在实际 `Executor` 上按 30 Hz 运行三种模式，记录每周期 deadline、耗时、过期块等；`artifacts/replay/` 是该回放的本机测量，延迟由人工注入（40 ms），用于核对调度、过期块与拒绝逻辑，不代表整机控制延迟。整机对比在真实推理与真实执行链上完成：推理导致的平均阻塞约 175 ms → 58 ms，连续任务平均时长约 30.7 s → 26.2 s，动态目标扰动任务成功率约 48% → 64%；对应整机日志未随本仓库发布。`runtime.run` 可接入实际 observe/consume 回调；Python 定时不保证硬实时。

实际 SmolVLA 权重入口：在独立环境 `pip install -r requirements-smolvla.txt`，运行 `python -m failurevla.checkpoint --checkpoint PATH --input observation.npz --instruction "grasp" --output actions.npy`。NPZ 需要 `state` 和 `image.<camera>` RGB uint8 数组；加载 checkpoint 的预处理和后处理以还原物理动作。参照 [LeRobot 模型文档](https://huggingface.co/lerobot/smolvla_base)；该入口输出物理动作，与残差头训练尺度需显式一致。

`failurevla.failure_aware.FailureAwareRefiner` 在状态历史的失败概率和进度条件下，对策略动作块生成有界残差；残差头零初始化，训练之前保留基础动作。`FailureAwareSmolVLA` 接收 SmolVLA 策略和观测、历史、动作转换回调，输出动作块与失败概率、进度、恢复决策；使用 `predict_with_diagnostics` 后由上层处理恢复或终止。`predict` 可接入现有执行器，遇到需要恢复的决策会停止并要求调用方处理。

使用按 episode 预先划分的 NPZ 训练：`python -m failurevla.train_failure_aware --data train.npz --output runs/failure_aware.pt`。数组为 `observation`、`state`、`action`（均为 `[batch, history, dim]`），`base_actions` 和 `target_actions`（均为 `[batch, horizon, action_dim]`），以及一维 `failure`、`progress`、`stage` 标签。动作必须使用同一归一化空间；故障编码参照 `representation.FAILURES`。运行时由调用方加载 checkpoint、创建对应尺寸的模型并设置 eval 模式，按具体 LeRobot 版本准备策略输入和历史。测试使用模拟策略，不提供真实训练结果；真机训练与对照指标见作者本地整机实验记录（未随仓库发布）。

`failurevla.synthetic_events` 加载 `source=synthetic_sdv` 的独立事件测试数据，并提供到预测头输入及粗粒度失败类别的显式映射。`python -m pytest -q tests/test_synthetic_events.py` 使用合成样本调用预测头和恢复控制器；

`failurevla.policy.SmolVLAAdapter` 接受已加载的 LeRobot 策略、观测编码和动作解码回调，调用 `predict_action_chunk`；参考 [LeRobot SmolVLA](https://huggingface.co/docs/lerobot/main/smolvla)。`MockPolicy` 仅用于接口测试。`failurevla.representation` 提供历史 GRU、失败类别、任务阶段和进度预测头及监督损失；`configs/training.json` 给出损失权重和重采样参数。需要使用有标签数据训练并保存权重。

对按完整轨迹划分好的训练集，可使用 `python -m failurevla.train_representation --data train.npz --output runs/failure_head.pt`。NPZ 字段是 `observation`、`state`、`action` 三组 `[样本, 历史长度, 维度]` 数组，`target_action`、`failure`、`progress`、`stage` 是对应监督标签。请先按轨迹划分数据集，再仅对训练集重采样。

`failurevla.recovery` 提供有预算的无恢复、固定重试、规则与可注入学习策略；`robot_backends/unitree_grasp_backend.py` 对接机器人仓库的回调式 bridge。AnyGrasp 辅助恢复通过该 bridge 获取候选并交由碰撞、可达和规划回调筛选。两个仓库之间的消息使用 `failurevla/contracts.py` 中的数据类；硬件集成时需配置实际的观测、规划和已审阅执行回调。

`failurevla.execution.Executor` 支持同步、朴素异步和状态对齐异步；异步推理由 `InferenceWorker` 执行，记录推理与等待时间，缓冲区支持提前重规划和过期块筛选。实验方法 B0–B7 的配置位于 `configs/`。运行时需提供实际环境的 episode 函数，其返回包含 `episode_id` 与实测指标的字典：

```bash
python -m failurevla.runner --method B6 --runner my_experiment:run_episode --log runs/episodes.jsonl
python -m failurevla.evaluation runs/episodes.jsonl
```

JSONL 支持 `task_success`、`grasp_success`、`failure_tp/fp/fn`、`recovery_attempts`、`recovery_successes`、`inference_blocking_s`、`task_time_s`、`stale_rejected`、`chunks_received`、`human_intervention`；无测量值保持缺失，不当作成功或失败。统计按方法分组，分别保留完整任务与抓取指标。

## 调度时延与本机测量

`python -m experiments.sim_grid.latency_run` 在真实 `Executor` 上以 30 Hz 定拍跑三种调度，计算负载为变步长 matmul 代理（不是 SmolVLA 权重）。三种模式的单周期控制线程耗时 p95 分别为 77.5 / 0.13 / 0.17 ms，deadline 超时率 25.4% / 0.0% / 0.0%。逐周期记录与会话参数在 `results/sim_grid/latency/`。

## 仿真消融

`python -m experiments.sim_grid.matrix` 按 B0–B7 跑 30 组配对条件、每方法 240 回合，阶段成功率为参数化模型，参数全部落在 `results/sim_grid/params.json`。结果与配对检验见 `results/sim_grid/README.md`。

这些回合的来源标记是 `procedural_simulation`，既不是 `real_robot` 也不是 `mujoco_simulation`；`strict_metrics` 会拒绝把不同来源混在一起统计。仓库内暂无真机任务成功率。

