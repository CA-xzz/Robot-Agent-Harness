# Robot Agent Harness

面向 RoboCasa 多阶段操作任务的机器人智能体框架。视觉语言模型根据相机观测和执行反馈生成 Python 策略，执行器调用机器人技能与 SmolVLA，并在失败后重新规划。

公开版本包含最终 Harness 实现，以及 Direct SmolVLA、GR00T N1.5 和 π0.5 的对比评测代码。模型权重、仿真资源和实验结果需在本地单独准备。

## 组成

```text
embodied_agent_harness/
├── planner/       # 视觉规划与外部规划接口
├── harness/       # 执行上下文、技能注册、策略运行器
├── skills/        # 机器人技能与 SmolVLA
├── environments/  # RoboCasa 观测和动作适配
├── baselines/     # GR00T、π0.5 下载与推理服务
├── evaluation/    # 任务执行、配对评测、源码快照
├── configs/       # 最终运行配置
├── scripts/       # 安装、下载、运行与结果校验
└── tests/         # 接口与复现流程检查
```

支持三个官方任务：`GetToastedBread`（烤面包）、`PrepareCoffee`（准备咖啡）和 `RecycleBottlesByType`（按材质分类瓶子）。机器人技能包括观察、移动、抓取、放置、开关门、按键、条件等待和 VLA 调用。

## 1. 安装环境

完整运行环境为 Linux x86_64、Python 3.11 和支持 CUDA 12.6 的 NVIDIA GPU，需要可用的 EGL 驱动。系统还需安装 Git、curl、Python venv 和编译工具。

```bash
git clone https://github.com/CA-xzz/Robot-Agent-Harness.git
cd Robot-Agent-Harness
RUA_PYTHON=python3.11 bash embodied_agent_harness/scripts/setup.sh
source embodied_agent_harness/scripts/env.sh
```

安装脚本创建独立 `.venv`，按 [依赖文件](requirements/runtime-linux-cu126.txt) 安装包，并获取固定提交的 RoboCasa 和 robosuite。上游训练依赖存在版本冲突，安装使用 `--no-deps` 和完整的推理依赖列表。环境检查会列出实际版本与声明差异。

服务器需额外指定 EGL 库时，可设置 `RUA_EGL_CACHE`。源码版本和许可证来源见 [第三方项目说明](THIRD_PARTY_NOTICES.md)。

## 2. 下载模型与资源

```bash
.venv/bin/python -m embodied_agent_harness.scripts.download_model
bash embodied_agent_harness/scripts/download_assets.sh \
  --packs tex tex_generative fixtures_lw objs_lw objs_objaverse
```

模型脚本下载固定版本的 SmolVLA 权重、处理器、骨干配置和 tokenizer，并记录文件哈希。仿真资源存入 `vendor/robocasa/robocasa/models/assets`。模型与资源适用各自的上游许可证。

| 内容 | 固定版本 |
|---|---|
| SmolVLA | `f7af588d11e30b0069f200792fb285904b74c80b` |
| SmolVLM2 配置与 tokenizer | `4cde9d208e19519c36917aa170fffc7e381aa0ad` |
| RoboCasa | `7bfc60c9d26c02506d4265cbe0e86b35e6e25d42` |
| robosuite | `5ce6643f3092639d08f7b0f90ed1c6a84f50552c` |

下载 Hugging Face 文件时可通过 `HF_ENDPOINT` 指定镜像，例如在命令前添加 `HF_ENDPOINT=https://hf-mirror.com`。

## 3. 配置规划器

```bash
cp embodied_agent_harness/configs/.env.example .env
```

填写 `OPENAI_API_KEY` 或 `VLM_API_KEY`，并设置支持图像输入和代码输出的 `VLM_MODEL`。API 根地址由 `VLM_BASE_URL` 指定；`VLM_API_STYLE` 支持 `responses` 和 `chat_completions`；服务不支持推理等级时，将 `VLM_REASONING_EFFORT` 设为空。

最终任务、模型路径和执行预算见 [config.yaml](embodied_agent_harness/configs/config.yaml)。相对路径以仓库根目录为基准。运行脚本自动加载 `.env`。仅执行 Direct SmolVLA 时无需规划器密钥。

原实验通过外部规划接口调用 `gpt-6.2-astra`，推理等级为 `low`。该接口需要独立的规划控制程序，协议见 [外部规划说明](docs/planners.md)。使用其他模型或 API 通道时，应记录相应设置并单独统计。

## 4. 检查安装

```bash
.venv/bin/python -m pytest -q
.venv/bin/python -m embodied_agent_harness.scripts.smoke_test \
  --task PrepareCoffee --seed 1 --steps 5 --vla \
  --output embodied_agent_harness/results/smoke
```

`smoke_test` 检查模型加载、图像与状态输入、动作输出和仿真执行。省略 `--task` 可检查全部三个任务。

## 5. 运行最终评测

```bash
.venv/bin/python -m embodied_agent_harness.scripts.run_campaign \
  --gpus 0 --episodes 10 --seed-start 1000 --planner api \
  --output embodied_agent_harness/results/comparison
```

该入口自动固定本次代码和配置，在三个任务上运行 Direct SmolVLA 与 Harness，共 60 个回合。完成后自动校验场景配对、动作记录、源码版本和官方任务状态，并生成汇总与 VLA 调用统计。

- 单任务运行：添加 `--tasks PrepareCoffee`。
- 仅运行直接模型：添加 `--methods direct`。
- 接入原实验规划通道：使用 `--planner subagent`，并启动自己的外部规划控制程序。
- 录制执行过程：添加 `--record-video`。
- 多 GPU：例如 `--gpus 0 1 2`，按任务分配进程。

同一种子共享初始场景。成功判定和步数上限采用 RoboCasa 官方定义；默认种子为 1000–1009，每回合最多重新规划 8 次。配置或代码变化时需使用新的输出目录。

输出包括 `summary.csv`、`episodes.csv`、`verification.json`、`vla_summary.json` 和逐回合动作记录，均保存在本地。需要单独重新检查时运行：

```bash
.venv/bin/python -m embodied_agent_harness.scripts.verify_results \
  --output embodied_agent_harness/results/comparison \
  --episodes 10 --seed-start 1000
```

使用外部规划器时，为检查命令添加 `--methods direct harness_subagent`。

## 6. 复现其他对比方法

[GR00T 与 π0.5 复现说明](docs/baselines.md) 提供独立环境安装、固定 checkpoint 下载、服务启动和完整评测命令。各方法复用上述 `comparison` 中的初始场景，使用相同种子和任务预算。

## 接口与复现范围

SmolVLA 接收三路 RGB 图像和 16 维机器人状态，输出 12 维动作。图像依次映射为 `camera1`、`camera2`、`camera3`，对应左侧、右侧与腕部相机。状态与动作转换由环境适配器处理，归一化与动作分块读取 checkpoint 配置。

`call_vla` 使用模型训练任务标签，并检查指定停止条件。传统技能读取仿真中的物体位置、接触和关节状态，规划器接收执行反馈。策略运行器限制 Python 操作和执行预算，运行于当前进程中。

代码、依赖、模型版本、种子和预算固定后可复现执行流程。规划服务的版本及采样行为仍可能影响逐回合结果；复现时应保留原始规划回复和实际返回的模型名称。

## 许可

本项目使用 [MIT 许可证](LICENSE)。贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。
