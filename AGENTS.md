# AGENTS.md

SpireNet 多人合作（Co-op）训练仓库。玩家端 Mod 与发版在 [lithegreat/sts2-ai](https://github.com/lithegreat/sts2-ai)。

## 核心不变量

1. **严格 POMDP**：观测只含玩家 UI 可见的白名单字段，严禁读取或泄露 `Rng`、种子、抽牌堆顺序、未揭示事件、未来掉落、怪物内部状态或对象哈希 / GUID。
2. **种子域隔离**：训练种子 `[0, 0x7FFFFFFF]` 与评估种子 `[0x80000000, 0xFFFFFFFF]` 互斥（`schemas/seed_domains_v1.json`、`python/sts2_rl/seeds.py`）；评估集不得进入训练采样。
3. **与 Mod 仓库只通过模型库交接**：`models/`（不受 Git 跟踪）的目录与 `card.json` 格式定义在 `python/sts2_rl/coop_gate.py`。两个仓库之间没有代码引用；改格式须同时改 Mod 仓库的 `python/sts2_export/model_release.py`。写库失败不得中断训练；已有条目不覆盖、不删除。
4. **模型架构变化**须先在 Mod 仓库支持（spirenet 提交、导出器、C# 引擎），否则发版时无法导出。观测编码表来自 `third_party/sts2-ai-core`。
5. **安全边界**：仓库内不硬编码机器路径；不创建计划任务、cron 或常驻服务；严禁向游戏原始安装目录或个人 Steam 存档写入文件。
6. 依赖声明在 `python/pyproject.toml`，由根目录 `uv.lock` 固定。`uv sync` 会移除锁外的包，训练运行期间不要执行。
7. 每次提交只含一个逻辑完整、可独立回滚的变更。文档与代码同步更新。

## 验证

```bash
cd python && python -m pytest -q && cd ..
```

## 任务路由

| 任务 | 入口 | 修改前必读 |
|---|---|---|
| 训练 / 评估 / 监控 / 模型库 | `python/sts2_rl/`、`configs/coop/`、`third_party/spirenet/` | `docs/README.md`、`docs/SPIRENET_COOP.md`、`docs/MONITORING.md` |
| 阶段结论 / 实验记录 / 研究报告 | `docs/TRAINING_REPORT.md` | `docs/TRAINING_REPORT.md`、`docs/SPIRENET_COOP.md` |
