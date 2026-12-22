# 图算法中的“白盒”与“黑盒”：从 Dijkstra 到图神经网络

《算法设计与分析》题目二 · 书面报告 · 罗亿丹负责撰写

**最终修订与本地技术复核完成。** [阅读最终 PDF](final_revision/小组项目报告_最终修订版.pdf) · [下载最终 Word](final_revision/小组项目报告_最终修订版.docx) · [质量审查](final_revision/最终质量审查报告.md) · [修改记录](final_revision/最终修改记录.md)

[历史 PDF](小组项目报告.pdf) · [历史 Word](小组项目报告.docx)

## 两个选路问题

- **先确定 B，为什么最后走 C？** 第 3.1 节用四路口手算展示，算法先找到经 B 的 11 分钟路线，再经 C 将记录更新为 5 分钟。表 1 记录拥堵后的松弛顺序，图 2 同时标出基础路线 A → B → D（3 分钟）和拥堵后的 A → C → D（5 分钟）。
- **走到 7，为什么又回到 8？** 第 3.5 节复盘正式实验中的 8 → 7 → 8。候选分数能说明程序如何选出下一步，但仅凭分数无法判断模型为什么偏向回头路。

## 阅读与复核

| 报告位置 | 复核重点 | 对照材料 |
| --- | --- | --- |
| 第二章、3.1 节 | Dijkstra 的松弛与前驱回溯、两种 GNN 使用边权的方式。四路口为自拟教学例。 | [A 的实验交接说明](../baseline/A_EXPERIMENT_HANDOFF.md) |
| 3.2 节 · 表 2 | 每次评测 504 条查询，三种方法、三个种子共 4,536 条路线记录。 | [正式实验设置](../baseline/FORMAL_EXPERIMENT.md) |
| 3.3 节 · 表 3、图 3 | 命中率与到达率按种子取均值，绕圈数为三次合计。 | [B 的主表与对比图](../baseline/results/b-report/main_results.md) |
| 3.4 节 · 表 4 | 从 180 条拥堵查询中单列原参考路线已非最优的 68 条。子组命中率以每次 68 条为分母。 | [68 条查询明细](../baseline/results/b-report/original_route_suboptimal_68.md) |
| 3.5–3.6 节、第四章 | 核对地图 `grid-10-400410005`、起点 8、终点 85，以及种子 `20261214` 在路口 7 的候选评分。 | [正式结果与绕圈记录](../baseline/results/formal-results/README.md) |

教学脚本复跑（从仓库根目录执行）

```bash
python baseline/dijkstra_baseline.py --output-dir /tmp/dijkstra-four-intersection
```
