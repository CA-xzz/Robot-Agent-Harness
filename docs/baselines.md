# GR00T 与 π0.5 复现

以下命令在仓库根目录执行，复用 README 中生成的 `embodied_agent_harness/results/comparison`。该目录包含三个任务各 10 个种子的初始场景；基线方法使用相同场景与官方步数上限。

## 固定模型

| 方法 | 模型来源 | 版本与路径 |
|---|---|---|
| GR00T N1.5 | `robocasa/robocasa365_checkpoints` | 修订 `c484448aba1a9b60a04c9b0ca117241518ea69f3`，任务组 checkpoint 60000 |
| π0.5 Human300 | 同上 | 同一修订，`pi05_pretrain_human300/multitask_learning/75000` |
| π0.5 瓶子专项 | `singhh5050/steer-ablation-20261113-pi05` | 修订 `a2ee789b776e3274116711f8eaf0f010dd3ce6cc`，`action_only/checkpoint_4000` |

瓶子专项模型也用于吐司与咖啡任务的迁移评测。三个任务均保持原始自然语言指令。模型权重和逐回合原始记录不随仓库分发。

## 1. 安装独立环境

先按 README 安装主环境，再执行：

```bash
RUA_PYTHON=python3.11 bash embodied_agent_harness/scripts/setup_baseline.sh groot
RUA_PYTHON=python3.11 bash embodied_agent_harness/scripts/setup_baseline.sh pi05
```

脚本分别创建 `.venv-groot` 与 `.venv-pi05`，使用 `requirements/` 下的固定版本列表。GR00T 的 FlashAttention 编译需要与 PyTorch 匹配的 CUDA Toolkit 和 `nvcc`，可用 `CUDA_HOME` 指定安装位置；编译并行数由 `MAX_JOBS` 控制。

外部源码固定为 Isaac-GR00T 的 `9d7d7a9eb7ad30bd8ce30448d9ab53a918b45b10` 和 OpenPI 的 `ca4c6d710db75e276bc7c866a57bd7e4aee5b6e8`。Eagle 配置随固定版本的 GR00T 源码提供。

## 2. 下载模型

```bash
.venv/bin/python -m embodied_agent_harness.baselines.download_groot \
  --output models/groot_n15_posttrained

.venv/bin/python -m embodied_agent_harness.baselines.download_pi05 \
  --variant human300 --output models/pi05_robocasa_human300

.venv/bin/python -m embodied_agent_harness.baselines.download_pi05 \
  --variant bottle --output models/pi05_bottle_finetuned
```

脚本验证上游文件校验信息并生成下载清单。π0.5 同时下载并校验 PaliGemma tokenizer，保存到 `.cache/openpi/big_vision`。Hugging Face 镜像可由 `HF_ENDPOINT` 指定。

## 3. GR00T 评测

先在一个终端启动 `composite_seen` 服务：

```bash
RUA_GPU=0 bash embodied_agent_harness/baselines/run_groot_server.sh \
  --checkpoint models/groot_n15_posttrained/composite_seen --port 8765
```

在另一终端运行吐司与咖啡任务：

```bash
RUA_GPU=0 bash embodied_agent_harness/scripts/run_baseline.sh \
  --config embodied_agent_harness/configs/groot_posttrained.yaml \
  --endpoint http://127.0.0.1:8765 \
  --tasks GetToastedBread PrepareCoffee \
  --reference-run embodied_agent_harness/results/comparison \
  --episodes 10 --seed-start 1000 \
  --output embodied_agent_harness/results/groot
```

停止前一个服务，使用 `composite_unseen` checkpoint 在同一端口重新启动。然后执行瓶子任务，写入同一评测目录：

```bash
RUA_GPU=0 bash embodied_agent_harness/baselines/run_groot_server.sh \
  --checkpoint models/groot_n15_posttrained/composite_unseen --port 8765
```

```bash
RUA_GPU=0 bash embodied_agent_harness/scripts/run_baseline.sh \
  --config embodied_agent_harness/configs/groot_posttrained.yaml \
  --endpoint http://127.0.0.1:8765 --tasks RecycleBottlesByType \
  --reference-run embodied_agent_harness/results/comparison \
  --episodes 10 --seed-start 1000 \
  --output embodied_agent_harness/results/groot
```

## 4. π0.5 评测

在一个终端启动 Human300 服务：

```bash
RUA_GPU=0 bash embodied_agent_harness/baselines/run_pi05_server.sh \
  --checkpoint models/pi05_robocasa_human300 --port 8766
```

在另一终端运行：

```bash
RUA_GPU=0 bash embodied_agent_harness/scripts/run_baseline.sh \
  --backend pi05 --endpoint http://127.0.0.1:8766 \
  --config embodied_agent_harness/configs/pi05_human300.yaml \
  --tasks GetToastedBread PrepareCoffee RecycleBottlesByType \
  --reference-run embodied_agent_harness/results/comparison \
  --episodes 10 --seed-start 1000 \
  --output embodied_agent_harness/results/pi05_human300
```

Human300 完成后停止服务，将服务 checkpoint 改为 `models/pi05_bottle_finetuned`；评测配置改为 `configs/pi05_bottle_finetuned.yaml`，输出目录改为 `results/pi05_bottle`。其余参数保持一致，即可完成瓶子专项模型在三个任务上的评测。

## 5. 校验结果

```bash
.venv/bin/python -m embodied_agent_harness.scripts.verify_baseline_results \
  --output embodied_agent_harness/results/groot --method direct_groot_n15_posttrained

.venv/bin/python -m embodied_agent_harness.scripts.verify_baseline_results \
  --output embodied_agent_harness/results/pi05_human300 --method direct_pi05_human300

.venv/bin/python -m embodied_agent_harness.scripts.verify_baseline_results \
  --output embodied_agent_harness/results/pi05_bottle --method direct_pi05_bottle_finetuned
```

默认校验三个任务、每任务 10 回合、种子 1000–1009。自定义任务或种子时，相应调整 `--tasks`、`--episodes` 与 `--seed-start`。每种方法的 `summary.csv` 给出各任务汇总，`episodes.csv` 给出逐回合记录。
