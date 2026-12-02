# 外部规划接口

API 规划通过 `.env` 配置，见 [README](../README.md)。外部控制程序也可通过文件提供规划策略：

```bash
RUA_GPU=0 bash embodied_agent_harness/scripts/run_evaluation.sh \
  --tasks PrepareCoffee --methods harness --episodes 1 --seed-start 1 \
  --planner subagent --subagent-timeout 900 \
  --output embodied_agent_harness/results/external_planner
```

每次规划在回合目录的 `planner_requests/NN/` 写入 `request.json` 和三张 JPEG 图像。请求包含模型名称、系统提示、技能接口、执行上下文及前一次策略。

外部程序读取请求与图像后，在同一目录写入 `response.json`。运行器本身不启动外部智能体服务，需另行接入规划程序。当前协议的模型名称与推理设置见 `SubagentPlanner`，回复中的 `model` 必须与请求一致。

```json
{
  "request_id": "与请求一致的标识",
  "request_sha256": "原始 request.json 文件的 SHA256",
  "model": "与请求一致的模型名称",
  "agent_task": "外部规划任务标识",
  "policy": "observation = observe()\n"
}
```

先写临时文件，再原子重命名为 `response.json`，以免读取到不完整回复。运行器检查请求标识、文件哈希与模型名称，随后使用同一策略执行器和机器人技能执行。

该接口不提供逐请求 token 计数，回合记录中的 `planner_token_usage_available` 为 `false`。规划等待时间计入回合耗时。请求、图像与回复保存在本地结果目录。
