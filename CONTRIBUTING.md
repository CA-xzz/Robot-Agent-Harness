# 贡献指南

欢迎提交问题和 Pull Request。问题描述请包含运行命令、Python 与依赖版本，以及可复现问题的最小示例。请删除日志中的密钥和个人路径。

开发环境的安装方式见 [README](README.md)。修改后运行相关测试，并在 Pull Request 中说明行为变化及验证方式。

```bash
.venv/bin/python -m pytest -q
python3 scripts/check_public_files.py
```

本仓库维护代码、测试、配置模板和使用文档。实验结果、模型权重、数据集、运行日志、视频及本地凭证不纳入提交。新增依赖应说明来源与用途，第三方文件应保留原有许可证。
