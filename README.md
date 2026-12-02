# Robot Agent Harness

[项目主页](https://ca-xzz.github.io/embodied-ai-research/agent-harness/) · [系统架构](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#architecture) · [演示视频](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#videos) · [复现指南](docs/reproduction.md)

面向长程操作的具身智能 Agent Harness。视觉语言模型根据场景观测和执行反馈生成 Python 策略，统一调用几何控制与 SmolVLA 学习型技能，通过条件检查和重新规划完成多阶段任务。

项目基于 RoboCasa365，包含最终 Harness 实现，以及 Direct SmolVLA、GR00T N1.5 和 π0.5 的对比评测代码。

## 方法

- **代码规划**：VLM 根据语言指令、三视角 RGB、任务上下文和技能接口生成 Python 策略。
- **统一技能接口**：封装移动、抓取、放置、开关门和按键操作，通过 `call_vla()` 调用 SmolVLA。
- **受限执行**：检查策略语法与函数调用，限制循环、操作次数和执行时间。
- **反馈与恢复**：技能返回实际执行结果和失败原因；策略可继续执行，或将新观测交给规划器重新规划。

SmolVLA 接收三路 RGB 图像和 16 维状态，输出 12 维动作。几何技能读取仿真中的物体位置、接触和关节状态，规划器接收这些反馈。系统结构与技能调用示例见[项目主页](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#architecture)。

## 结果

在 RoboCasa365 的吐司、咖啡和瓶子分类任务中，每种方法在每项任务上运行 10 回合，使用相同初始场景，按官方完整任务条件统计成功率。结果见[展示页面](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#experiments)。

| 方法 | 吐司 | 咖啡 | 瓶子分类 | 总体 |
|---|---:|---:|---:|---:|
| SmolVLA（目标任务微调） | 0/10（0%） | 0/10（0%） | 0/10（0%） | 0/30（0%） |
| GR00T N1.5（官方任务组微调） | 0/10（0%） | 1/10（10%） | 7/10（70%） | 8/30（26.7%） |
| π0.5（官方 Human300） | 0/10（0%） | 0/10（0%） | 0/10（0%） | 0/30（0%） |
| π0.5（第三方瓶子专项微调） | 0/10（0%） | 0/10（0%） | 4/10（40%） | 4/30（13.3%） |
| **Agent Harness** | **6/10（60%）** | **3/10（30%）** | **7/10（70%）** | **16/30（53.3%）** |

Harness 总体成功率为 **53.3%**，较直接运行 SmolVLA 提高 **53.3 个百分点**。瓶子分类与 GR00T N1.5 同为 70%，咖啡任务成功率为 30%。

## 安装

环境：Linux x86_64、Python 3.11、PyTorch 2.7.1、CUDA 12.6、MuJoCo 3.3.1、LeRobot 0.4.4 和 EGL。RoboCasa、robosuite 与模型版本由安装及下载脚本固定。

```bash
git clone https://github.com/CA-xzz/Robot-Agent-Harness.git
cd Robot-Agent-Harness
RUA_PYTHON=python3.11 bash embodied_agent_harness/scripts/setup.sh
source embodied_agent_harness/scripts/env.sh

# 下载 SmolVLA、处理器、骨干配置与 tokenizer
.venv/bin/python -m embodied_agent_harness.scripts.download_model

# 下载场景资源
bash embodied_agent_harness/scripts/download_assets.sh \
  --packs tex tex_generative fixtures_lw objs_lw objs_objaverse

cp embodied_agent_harness/configs/.env.example .env
```

在 `.env` 中填写 `OPENAI_API_KEY` 或 `VLM_API_KEY`，并设置 `VLM_MODEL`。任务与执行预算见 [config.yaml](embodied_agent_harness/configs/config.yaml)。仓库不包含模型权重、数据集和原始实验日志。

完整依赖、固定版本、EGL 设置与下载镜像说明见[复现指南](docs/reproduction.md)。

## 运行

先检查模型加载、观测与仿真执行：

```bash
.venv/bin/python -m embodied_agent_harness.scripts.smoke_test \
  --task PrepareCoffee --seed 1 --steps 5 --vla \
  --output embodied_agent_harness/results/smoke
```

运行 Direct SmolVLA 与 Harness 的配对评测：

```bash
.venv/bin/python -m embodied_agent_harness.scripts.run_campaign \
  --gpus 0 --episodes 10 --seed-start 1000 --planner api \
  --output embodied_agent_harness/results/comparison
```

入口自动保存固定源码与配置，并在完成后校验结果。`--tasks PrepareCoffee` 可指定单个任务，`--methods direct` 仅运行 SmolVLA，`--record-video` 保存执行视频。

展示结果使用 `gpt-6.2-astra`、`low` 推理等级和外部规划通道。复现该通道时使用 `--planner subagent`，并按[外部规划协议](docs/planners.md)接入规划控制程序。上面的 API 命令用于独立运行，规划模型与通道变化时需单独统计结果。

GR00T 与 π0.5 复用相同的初始场景；模型下载、独立环境、服务启动与评测命令见[对比方法复现说明](docs/baselines.md)。

## 展示页面

项目主页：[面向长程操作的具身智能 Agent Harness](https://ca-xzz.github.io/embodied-ai-research/agent-harness/)。

- [系统架构与技能调用](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#architecture)
- [吐司：完整回合与取出装盘节选](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#toast-demo)
- [咖啡：VLA 返回后的技能接续](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#coffee-demo)
- [瓶子分类：抓取失败后的重新规划](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#bottles-demo)
- [真机长程操作演示](https://ca-xzz.github.io/embodied-ai-research/agent-harness/#real-scene-demo)

## 代码结构

```text
embodied_agent_harness/
├── planner/       # 视觉规划与外部规划接口
├── harness/       # 上下文、技能注册与策略运行器
├── skills/        # 几何控制与 SmolVLA 技能
├── environments/  # RoboCasa 观测与动作适配
├── baselines/     # GR00T、π0.5 下载与推理服务
├── evaluation/    # 任务执行、配对评测与源码快照
├── configs/       # 最终运行配置
├── scripts/       # 安装、下载、运行与结果校验
└── tests/         # 接口与复现流程检查
```

## 许可证

[MIT License](LICENSE)。第三方项目见[来源与许可说明](THIRD_PARTY_NOTICES.md)，贡献方式见 [CONTRIBUTING.md](CONTRIBUTING.md)。
