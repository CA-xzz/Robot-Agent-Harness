# GR00T 与 π0.5

两个模型通过独立 Python 进程提供本机 HTTP 推理服务，仿真进程调用客户端取得动作。独立环境分别使用 `.venv-groot` 和 `.venv-pi05`，以保留各自的依赖版本。

## 外部源码与环境

```bash
.venv/bin/python -m embodied_agent_harness.scripts.setup_sources --include-baselines
```

脚本下载固定版本的 `vendor/Isaac-GR00T` 和 `vendor/openpi-robocasa`，并生成服务启动时使用的源码版本文件。

GR00T 环境需按所下载源码的安装说明准备，包括 PyTorch、Transformers、FlashAttention、Diffusers 和 Albumentations。使用 `.venv-groot/bin/python` 作为该环境的 Python。π0.5 可创建 Python 3.11 环境并安装本项目提供的推理依赖：

```bash
python3.11 -m venv .venv-pi05
.venv-pi05/bin/python -m pip install \
  -r embodied_agent_harness/baselines/pi05_requirements.txt
```

模型依赖的 tokenizer、视觉编码器配置和其他辅助资源也需按上游说明准备。启动脚本启用离线推理，π0.5 的辅助缓存目录为 `.cache/openpi`。

## GR00T N1.5

下载脚本获取 RoboCasa 发布的任务组 checkpoint，并保存文件校验信息：

```bash
.venv/bin/python -m embodied_agent_harness.baselines.download_groot \
  --output models/groot_n15_posttrained

RUA_GPU=0 bash embodied_agent_harness/baselines/run_groot_server.sh \
  --checkpoint models/groot_n15_posttrained/composite_seen --port 8765
```

`GetToastedBread` 和 `PrepareCoffee` 使用 `composite_seen`；`RecycleBottlesByType` 使用 `composite_unseen`，需用对应 checkpoint 启动服务。

在另一终端运行评测。`--reference-run` 指向自己通过 `run_campaign` 生成的配对场景目录，种子范围应与该目录一致。

```bash
RUA_GPU=0 bash embodied_agent_harness/scripts/run_baseline.sh \
  --config embodied_agent_harness/configs/groot_posttrained.yaml \
  --endpoint http://127.0.0.1:8765 \
  --tasks GetToastedBread PrepareCoffee \
  --reference-run embodied_agent_harness/results/comparison \
  --episodes 10 --seed-start 1000 \
  --output embodied_agent_harness/results/groot
```

## π0.5

默认下载 RoboCasa Human300 多任务 checkpoint：

```bash
.venv/bin/python -m embodied_agent_harness.baselines.download_pi05 \
  --output models/pi05_robocasa_human300

RUA_GPU=0 bash embodied_agent_harness/baselines/run_pi05_server.sh \
  --checkpoint models/pi05_robocasa_human300 --port 8766
```

在另一终端调用服务：

```bash
RUA_GPU=0 bash embodied_agent_harness/scripts/run_baseline.sh \
  --backend pi05 --endpoint http://127.0.0.1:8766 \
  --config embodied_agent_harness/configs/pi05_human300.yaml \
  --tasks GetToastedBread PrepareCoffee RecycleBottlesByType \
  --reference-run embodied_agent_harness/results/comparison \
  --episodes 10 --seed-start 1000 \
  --output embodied_agent_harness/results/pi05
```

`download_pi05` 支持 `--repo`、`--revision` 和 `--prefix`，用于下载具有相同 OpenPI 存储格式的 checkpoint。瓶子专项配置和迁移配置保留在 `configs/`，使用前需准备对应模型，并核对任务范围、归一化统计和动作接口。

下载脚本默认使用 `hf-mirror.com`，验证下载文件的校验信息。权重下载清单由脚本生成，服务启动时据此检查文件。仓库不包含 checkpoint、下载清单或评测输出。
