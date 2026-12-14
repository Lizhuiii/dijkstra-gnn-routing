# 阶段 4 保留测试图流程验收

在 4 张保留地图上，三种方法各评测 24 条相同查询。模型权重来自阶段 3 的 RTX 3090 训练，阶段 4 的路径评测在 CPU 上执行。

| 方法 | 最短到达 | 绕路到达 | 绕圈 |
| --- | ---: | ---: | ---: |
| Dijkstra | 24 | 0 | 0 |
| 边权 GNN | 17 | 3 | 4 |
| 去边权 GNN | 8 | 16 | 0 |

[逐查询结果](test_results.csv)和[运行汇总](summary.json)用于流程验收与排查。汇总里的运行路径以 `baseline/` 为起点，原服务器绝对路径已改为相对路径。

从 `baseline/` 使用阶段 3 的两个权重文件与运行汇总复跑。输出目录需要尚未存在。

```bash
python eval_pilot_test.py --weights-dir runs/rtx3090-validation --output-dir runs/phase4-test-acceptance
```

本轮数据用于验收。正式实验使用新生成的固定测试清单。四条绕圈路径记录在 CSV 中，逐路口候选评分需在正式实验另行保存。
