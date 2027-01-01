# 文档索引（Documentation Index）

`sts2-ai-research` 是 SpireNet 多人合作（2P / 3P / 4P）训练、评估与本地模型库仓库。玩家端 Mod、`COOP.snm` 打包与发版位于 [lithegreat/sts2-ai](https://github.com/lithegreat/sts2-ai)。

---

## 1. 训练与调优（Training）

| 文档 | 内容简介 |
|---|---|
| [训练与研究报告（TRAINING_REPORT.md）](./TRAINING_REPORT.md) | 阶段性训练与研究总结：当前最佳模型与盲测成绩、模型库演进、关键实验结论、输出头重训、已知短板与下一步计划。 |
| [SpireNet 多人合作训练详解（SPIRENET_COOP.md）](./SPIRENET_COOP.md) | 微调启动器、三层配置预设、全 6 角色控制模块嫁接与 SWA、零重启热调参、自动驾驶、配对盲测、训练 A/B 与输出头重训的完整操作说明。 |
| [实时训练监控指南（MONITORING.md）](./MONITORING.md) | 实时中文 Web 作战大屏（`coop_monitor.py`）、TensorBoard 桥接与 Steam 好友状态播报的使用方式。 |

## 2. 工程与协作（Engineering）

| 文档 | 内容简介 |
|---|---|
| [仓库说明（README.md）](../README.md) | 环境准备、快速开始、本地模型库交接与许可说明。 |
| [AI 编程代理指引（AGENTS.md）](../AGENTS.md) | 核心不变量（严格 POMDP、种子域隔离、跨仓边界、安全边界）、验证命令与任务路由。 |

---

- 跨仓兼容性与共享核心：见 `third_party/sts2-ai-core/docs/CROSS_MOD_COMPAT.md`（随子模块更新）。
- 玩家端文档（安装、按键、HUD、联机）：见 [sts2-ai 文档站](https://lithegreat.github.io/sts2-ai/) 与 [sts2-ai/docs/](https://github.com/lithegreat/sts2-ai/tree/main/docs)。
