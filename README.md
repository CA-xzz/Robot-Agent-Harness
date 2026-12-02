# Robot Agent Harness

面向 RoboCasa 多阶段操作任务的机器人智能体执行框架。视觉语言模型根据相机观测和环境反馈生成 Python 策略，执行器调用机器人技能与 SmolVLA，并在执行失败后重新规划。

仓库提供代码、测试、配置示例和使用文档。模型权重、仿真资源、数据集及实验结果需在本地单独准备。

## 功能

- **视觉规划**：支持 Responses 与 Chat Completions 格式的视觉模型接口，也提供基于文件的外部规划接口。
- **技能执行**：提供观察、移动、抓取、放置、开关门、按键、条件等待和 VLA 调用。
- **策略运行**：检查策略的 Python 语法结构，限制可用操作、执行时间和重新规划次数。
- **模型适配**：集成 SmolVLA，提供 GR00T N1.5 与 π0.5 的独立推理服务和客户端。
- **配对评测**：保存并复用同一随机种子的初始场景，记录动作、技能反馈与官方任务状态。
- **调试工具**：提供环境检查、技能诊断、动作回放和视频标注脚本。

```mermaid
flowchart LR
    A[RoboCasa 观测] --> B[视觉语言规划器]
    B --> C[Python 策略执行器]
    C --> D[机器人技能]
    C --> E[SmolVLA]
    D --> F[RoboCasa 仿真]
    E --> F
    F --> A
```

默认支持以下 RoboCasa 任务：

| 任务 | 内容 |
|---|---|
| `GetToastedBread` | 烤制面包并放入盘中 |
| `PrepareCoffee` | 取杯、放入咖啡机并启动设备 |
| `RecycleBottlesByType` | 按材质分类整理瓶子 |

## 目录结构

```text
Robot-Agent-Harness/
├── embodied_agent_harness/
│   ├── configs/          # 配置与手工策略示例
│   ├── planner/          # 视觉规划与文件交互接口
│   ├── harness/          # 执行上下文、技能注册和策略运行器
│   ├── skills/           # 机器人技能与 SmolVLA 适配
│   ├── environments/     # RoboCasa 观测与动作转换
│   ├── baselines/        # GR00T、π0.5 下载与推理接口
│   ├── evaluation/       # 直接模型执行与 Harness 评测
│   ├── scripts/          # 安装、检查、评测和回放工具
│   └── tests/            # 单元测试
├── requirements/         # 推理环境依赖版本
├── scripts/              # 公开文件检查
├── docs/                 # 使用说明
├── .github/workflows/    # 自动检查
└── pyproject.toml
```

## 环境安装

完整推理环境使用 Linux x86_64、Python 3.11、支持 CUDA 的 NVIDIA GPU 和可用的 EGL 驱动。主要依赖包括 PyTorch 2.7.1、CUDA 12.6、MuJoCo 3.3.1、LeRobot 0.4.4、RoboCasa 1.0.1 和 robosuite 1.5.2。

```bash
git clone https://github.com/CA-xzz/Robot-Agent-Harness.git
cd Robot-Agent-Harness
RUA_PYTHON=python3.11 bash embodied_agent_harness/scripts/setup.sh
source embodied_agent_harness/scripts/env.sh
```

安装脚本创建 `.venv`，按 [依赖版本文件](requirements/runtime-linux-cu126.txt) 安装推理环境，再获取固定提交的 RoboCasa 和 robosuite。Git、curl、Python venv 和系统编译工具需预先安装；驱动由系统提供。依赖文件来自 Linux 推理环境，部分上游包的训练依赖版本声明存在冲突，因此脚本使用 `--no-deps` 安装已列出的包，并通过导入、单元测试和仿真检查确认实际运行状态。

如已有兼容的 LeRobot 环境，可通过以下脚本复用其依赖。该方式要求原环境持续存在。

```bash
RUA_BASE_PYTHON=/path/to/existing/.venv/bin/python \
  bash embodied_agent_harness/scripts/setup_existing.sh
```

`RUA_EGL_CACHE` 可指定额外的 NVIDIA EGL 库目录；默认检查项目下的 `.cache/nvidia`。通常使用系统 EGL 驱动即可。

## 准备模型与仿真资源

下载 SmolVLA 策略及其处理器文件：

```bash
.venv/bin/python -m embodied_agent_harness.scripts.download_model \
  --output models/smolvla_robocasa
```

策略权重包含视觉语言骨干参数，还需准备骨干模型的配置和 tokenizer：

```bash
.venv/bin/python - <<'PY'
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="HuggingFaceTB/SmolVLM2-500M-Video-Instruct",
    local_dir="models/SmolVLM2-500M-Video-Instruct",
    allow_patterns=["*.json", "*.txt", "*.model", "*.jinja", "*.tiktoken"],
)
PY
```

下载场景使用的纹理、家具与物体资源：

```bash
bash embodied_agent_harness/scripts/download_assets.sh \
  --packs tex tex_generative fixtures_lw objs_lw objs_objaverse
```

资源保存在 `vendor/robocasa/robocasa/models/assets`，下载缓存保存在 `downloads`。资源体积较大，可按任务需要选择 `--packs`。模型和资源均按上游许可证使用，来源见 [第三方项目说明](THIRD_PARTY_NOTICES.md)。

## 配置规划模型

```bash
cp embodied_agent_harness/configs/.env.example .env
```

在 `.env` 中设置 `OPENAI_API_KEY` 或 `VLM_API_KEY`，并将 `VLM_MODEL` 改为所用服务支持的视觉模型名称。

| 变量 | 作用 |
|---|---|
| `VLM_BASE_URL` | API 根地址，默认 `https://api.openai.com/v1` |
| `VLM_MODEL` | 支持图像输入和代码输出的模型名称 |
| `VLM_API_STYLE` | `responses` 或 `chat_completions` |
| `VLM_REASONING_EFFORT` | Responses 推理设置；服务不支持时设为空 |
| `RUA_GPU` | 启动脚本使用的 GPU 编号 |

任务、模型路径和执行预算在 [config.yaml](embodied_agent_harness/configs/config.yaml) 中配置。模型路径支持环境变量；相对路径以仓库根目录为基准。`.env` 由 `run_evaluation.sh` 加载，直接运行 Python 模块时需自行导出相应环境变量。

## 运行

以下命令均在仓库根目录执行。

### 环境检查

```bash
source embodied_agent_harness/scripts/env.sh
.venv/bin/python -m embodied_agent_harness.scripts.check_environment
.venv/bin/python -m pytest -q
.venv/bin/python -m embodied_agent_harness.scripts.smoke_test \
  --task PrepareCoffee --seed 1 \
  --output embodied_agent_harness/results/smoke
```

给 `smoke_test` 添加 `--vla` 可检查 SmolVLA 加载和推理。

### 单任务试跑

```bash
RUA_GPU=0 bash embodied_agent_harness/scripts/run_evaluation.sh \
  --tasks PrepareCoffee --methods harness \
  --episodes 1 --seed-start 1 --planner api \
  --output embodied_agent_harness/results/harness_demo
```

仅运行 SmolVLA 时，将 `--methods harness` 改为 `--methods direct`，无需规划模型 API。添加 `--record-video` 可保存执行视频。

### 多任务配对评测

```bash
.venv/bin/python -m embodied_agent_harness.scripts.run_campaign \
  --gpus 0 --episodes 10 --seed-start 1000 \
  --output embodied_agent_harness/results/comparison

.venv/bin/python -m embodied_agent_harness.scripts.verify_results \
  --output embodied_agent_harness/results/comparison \
  --episodes 10 --seed-start 1000
```

`run_campaign` 按任务分配进程，每个任务依次运行 Direct SmolVLA 与 Harness。同一种子共享初始场景，任务完成状态由 RoboCasa 的官方条件判断。输出包含逐回合记录、动作、场景快照及汇总，均保存在本地 `results/`。

传统技能读取仿真中的物体位置、接触和关节状态，规划器接收这些反馈。比较不同方法时，应同时说明其观测和控制方式。

### 其他模型与外部规划

- [GR00T 与 π0.5 使用说明](docs/baselines.md)：独立推理环境、服务启动和配对评测。
- [外部规划接口](docs/planners.md)：`--planner subagent` 的请求与回复文件格式。
- `--planner manual --policy-dir <目录>`：从本地 Python 文件读取策略。

## 模型接口

SmolVLA 使用三路 RGB 图像和 16 维机器人状态，输出 12 维动作。相机映射为：

| RoboCasa 相机 | 模型输入 |
|---|---|
| `robot0_agentview_left` | `camera1` |
| `robot0_agentview_right` | `camera2` |
| `robot0_eye_in_hand` | `camera3` |

状态包含底盘位置与姿态、相对末端位置与姿态，以及夹爪状态。动作经具名控制接口映射到机器人底盘、升降关节、手臂和夹爪。归一化和动作分块读取 checkpoint 配置。

`call_vla` 的 `task_label` 使用 checkpoint 训练任务标签；`instruction` 记录调用目的。技能返回是否达到指定条件，动作预算耗尽时返回失败。规划器可据此选择后续动作或重新规划。

策略执行器在当前进程中运行，限制导入、属性访问和函数调用；它适用于本框架生成的策略，不提供进程级隔离。

## 开发与许可

轻量检查可在未下载模型和场景资源时运行，具体命令见 [CI 配置](.github/workflows/ci.yml)。完整测试需要安装 RoboCasa 和 robosuite，完整任务执行还需要模型、资源和 GPU。

贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。本项目使用 [MIT 许可证](LICENSE)。
