"""Build the B deliverable: three-scenario main table, hit/arrival chart, 68-query list.

Reads the archived per-query routes of the three formal seeds, recomputes every
metric used in the report, cross-checks them against verified_metrics.csv, and
writes the B artefacts to results/b-report/.

Usage (from baseline/):
    python b_report.py
    python b_report.py --archive results/formal-results/formal-experiment-results.zip --output-dir results/b-report
"""

import argparse
import csv
import io
import zipfile
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dijkstra_baseline import recover_path
from formal_data import materialize_graph, read_manifest
from routing_data import label_target

METHODS = ("dijkstra", "edge_aware", "edge_blind")
METHOD_LABEL = {"dijkstra": "Dijkstra", "edge_aware": "边权 GNN", "edge_blind": "去边权 GNN"}
CONDITIONS = ("in_distribution", "larger", "congestion")
CONDITION_LABEL = {"in_distribution": "同分布", "larger": "规模外推", "congestion": "拥堵配对"}
COLORS = {"dijkstra": "#7f7f7f", "edge_aware": "#2f6fb5", "edge_blind": "#d9822b"}


def load_rows(archive):
    """Read one routes.csv per seed out of the archived experiment zip."""
    rows_by_seed = {}
    with zipfile.ZipFile(archive) as bundle:
        for name in bundle.namelist():
            parts = name.split("/")
            if len(parts) != 3 or parts[1] != "evaluation" or parts[2] != "routes.csv":
                continue
            seed = int(parts[0].split("-")[-1])
            text = bundle.read(name).decode("utf-8")
            rows = list(csv.DictReader(io.StringIO(text)))
            rows_by_seed[seed] = rows
    if len(rows_by_seed) != 3:
        raise SystemExit(f"Expected three seed folders in {archive}, found {sorted(rows_by_seed)}")
    return rows_by_seed


def as_bool(text):
    return text == "True"


def is_arrived(row):
    return row["status"] in ("optimal", "suboptimal")


def is_cycle(row):
    return row["status"] == "not_arrived" and row["failure_reason"] == "cycle"


def aggregate(rows_by_seed):
    """Per-seed group metrics, then the three-seed summary used by the report."""
    per_seed = []
    for seed, rows in sorted(rows_by_seed.items()):
        for condition in CONDITIONS:
            for method in METHODS:
                group = [r for r in rows if r["condition"] == condition and r["method"] == method]
                arrived = [r for r in group if is_arrived(r)]
                per_seed.append(
                    {
                        "seed": seed,
                        "condition": condition,
                        "method": method,
                        "queries": len(group),
                        "optimal": sum(1 for r in group if r["status"] == "optimal"),
                        "arrived": len(arrived),
                        "cycles": sum(1 for r in group if is_cycle(r)),
                        "mean_extra_cost": (
                            sum(float(r["extra_cost"]) for r in arrived) / len(arrived)
                            if arrived
                            else 0.0
                        ),
                    }
                )
    for row in per_seed:
        row["optimal_rate"] = row["optimal"] / row["queries"]
        row["arrival_rate"] = row["arrived"] / row["queries"]

    summary = []
    for condition in CONDITIONS:
        for method in METHODS:
            cells = [r for r in per_seed if r["condition"] == condition and r["method"] == method]
            hit = [c["optimal_rate"] for c in cells]
            reach = [c["arrival_rate"] for c in cells]
            extra = [c["mean_extra_cost"] for c in cells]
            summary.append(
                {
                    "condition": condition,
                    "method": method,
                    "queries": cells[0]["queries"],
                    "optimal_rate": sum(hit) / len(hit),
                    "optimal_rate_min": min(hit),
                    "optimal_rate_max": max(hit),
                    "arrival_rate": sum(reach) / len(reach),
                    "arrival_rate_min": min(reach),
                    "arrival_rate_max": max(reach),
                    "mean_extra_cost": sum(extra) / len(extra),
                    "cycles": sum(c["cycles"] for c in cells),
                }
            )
    return per_seed, summary


def verify_against_archive(per_seed, verified_path):
    """Refuse to publish numbers that disagree with the archived verified table."""
    problems = []
    checked = 0
    with verified_path.open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            if row["group"] != "all":
                continue
            key = (int(row["seed"]), row["condition"], row["method"])
            cell = next(
                (
                    r
                    for r in per_seed
                    if (r["seed"], r["condition"], r["method"]) == key
                ),
                None,
            )
            if cell is None:
                problems.append(f"missing recomputed cell {key}")
                continue
            if cell["queries"] != int(row["queries"]):
                problems.append(f"{key}: queries {cell['queries']} != {row['queries']}")
            if cell["optimal"] != int(row["optimal"]):
                problems.append(f"{key}: optimal {cell['optimal']} != {row['optimal']}")
            if cell["arrived"] != int(row["arrived"]):
                problems.append(f"{key}: arrived {cell['arrived']} != {row['arrived']}")
            if abs(cell["optimal_rate"] - float(row["optimal_rate"])) > 1e-12:
                problems.append(f"{key}: optimal_rate mismatch")
            if abs(cell["arrival_rate"] - float(row["arrival_rate"])) > 1e-12:
                problems.append(f"{key}: arrival_rate mismatch")
            if abs(cell["mean_extra_cost"] - float(row["mean_extra_cost_among_arrivals"])) > 1e-9:
                problems.append(f"{key}: mean_extra_cost mismatch")
            if cell["cycles"] != int(row["cycles"]):
                problems.append(f"{key}: cycles {cell['cycles']} != {row['cycles']}")
            checked += 1
    if problems:
        raise SystemExit("Recomputed metrics disagree with verified_metrics.csv:\n  " + "\n  ".join(problems))
    return checked


def congestion_reference(manifest_path):
    """Rebuild the clean reference route and price it on the congested graph."""
    manifest = read_manifest(manifest_path)
    reference = {}
    for record in manifest["maps"]:
        if record["split"] != "in_distribution":
            continue
        clean = materialize_graph(record)
        congested = {node: dict(neighbors) for node, neighbors in clean.items()}
        for first, second, original, increased in record["congestion_edges"]:
            congested[first][second] = congested[second][first] = increased
        for target_text, sources in record["endpoints"].items():
            target = int(target_text)
            clean_dist, clean_prev, _ = label_target(clean, target)
            new_dist, _, _ = label_target(congested, target)
            for source in sources:
                old_path = list(reversed(recover_path(target, source, clean_dist, clean_prev)))
                old_cost = sum(congested[u][v] for u, v in zip(old_path, old_path[1:]))
                reference[f"{record['map_id']}:{source}:{target}"] = {
                    "map_id": record["map_id"],
                    "map_nodes": record["side"] ** 2,
                    "source": source,
                    "target": target,
                    "new_optimal_cost": new_dist[source],
                    "original_route_cost": old_cost,
                    "gap": old_cost - new_dist[source],
                    "original_path": old_path,
                }
    return reference


def collect_suboptimal(rows_by_seed, reference):
    """Rows of the 68 queries whose clean reference route is no longer optimal."""
    seeds = sorted(rows_by_seed)
    flagged = {}
    for seed in seeds:
        for row in rows_by_seed[seed]:
            if row["condition"] == "congestion" and as_bool(row["original_route_now_suboptimal"]):
                flagged.setdefault(row["pair_id"], set()).add(seed)
    flagged = {pair: hit for pair, hit in flagged.items() if len(hit) == len(seeds)}
    if len({len(rows_by_seed[s]) for s in seeds}) != 1:
        raise SystemExit("Seed folders disagree on route count")

    out = []
    for pair_id in sorted(flagged, key=lambda p: reference[p]["map_id"] if p in reference else p):
        info = reference[pair_id]
        if info["gap"] <= 0:
            raise SystemExit(f"Manifest reconstruction disagrees with the archive on {pair_id}")
        entry = dict(info, pair_id=pair_id)
        for method in METHODS:
            hits, arrivals, statuses = [], [], []
            for seed in seeds:
                row = next(
                    r
                    for r in rows_by_seed[seed]
                    if r["pair_id"] == pair_id and r["condition"] == "congestion" and r["method"] == method
                )
                hits.append(row["status"] == "optimal")
                arrivals.append(is_arrived(row))
                statuses.append(row["status"] if row["status"] != "not_arrived" else row["failure_reason"])
            entry[f"{method}_hits"] = hits
            entry[f"{method}_arrivals"] = arrivals
            entry[f"{method}_statuses"] = statuses
        out.append(entry)
    return out, seeds


def write_main_table(summary, out_dir):
    fields = [
        "condition",
        "condition_label",
        "method",
        "method_label",
        "queries_per_seed",
        "optimal_rate",
        "optimal_rate_min",
        "optimal_rate_max",
        "arrival_rate",
        "arrival_rate_min",
        "arrival_rate_max",
        "mean_extra_cost",
        "cycles_total",
    ]
    with (out_dir / "main_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for cell in summary:
            writer.writerow(
                {
                    "condition": cell["condition"],
                    "condition_label": CONDITION_LABEL[cell["condition"]],
                    "method": cell["method"],
                    "method_label": METHOD_LABEL[cell["method"]],
                    "queries_per_seed": cell["queries"],
                    "optimal_rate": f"{cell['optimal_rate']:.6f}",
                    "optimal_rate_min": f"{cell['optimal_rate_min']:.6f}",
                    "optimal_rate_max": f"{cell['optimal_rate_max']:.6f}",
                    "arrival_rate": f"{cell['arrival_rate']:.6f}",
                    "arrival_rate_min": f"{cell['arrival_rate_min']:.6f}",
                    "arrival_rate_max": f"{cell['arrival_rate_max']:.6f}",
                    "mean_extra_cost": f"{cell['mean_extra_cost']:.4f}",
                    "cycles_total": cell["cycles"],
                }
            )


def pct(value):
    return f"{value * 100:.2f}%"


def write_main_markdown(summary, per_seed, suboptimal, seeds, checked, out_dir):
    lines = [
        "# 题目二正式结果主表与图表（B）",
        "",
        "三个训练种子（" + "、".join(str(s) for s in seeds) + "）共用同一批固定测试清单。"
        f"下表所有数字均由归档的逐查询记录重新汇总，并与 `verified_metrics.csv` 逐单元格核对（{checked} 个分种子分组一致）。",
        "",
        "## 1 三场景主结果表",
        "",
        "| 场景 | 方法 | 每种子查询数 | 最短路线命中率 | 合法到达率 | 到达后额外代价 | 绕圈合计 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in summary:
        lines.append(
            "| {condition} | {method} | {queries} | {hit} | {reach} | {extra:.2f} | {cycles} |".format(
                condition=CONDITION_LABEL[cell["condition"]],
                method=METHOD_LABEL[cell["method"]],
                queries=cell["queries"],
                hit=pct(cell["optimal_rate"]),
                reach=pct(cell["arrival_rate"]),
                extra=cell["mean_extra_cost"],
                cycles=cell["cycles"],
            )
        )
    lines += [
        "",
        "图：[命中率与到达率对比图](hit_rate_arrival_rate.png)（矢量版 [PDF](hit_rate_arrival_rate.pdf)）。",
        "",
        "## 2 分种子明细与范围",
        "",
        "命中率和到达率取三次均值；范围给出三次运行的最小值与最大值，用于核对离散程度。绕圈合计为三次运行之和，同一查询可能跨种子重复计数。",
        "",
        "| 场景 | 方法 | 命中率均值 | 命中率范围 | 到达率均值 | 到达率范围 | 绕圈 |",
        "| --- | --- | ---: | --- | ---: | --- | ---: |",
    ]
    for cell in summary:
        lines.append(
            "| {condition} | {method} | {hit} | {lo} – {hi} | {reach} | {rlo} – {rhi} | {cycles} |".format(
                condition=CONDITION_LABEL[cell["condition"]],
                method=METHOD_LABEL[cell["method"]],
                hit=pct(cell["optimal_rate"]),
                lo=pct(cell["optimal_rate_min"]),
                hi=pct(cell["optimal_rate_max"]),
                reach=pct(cell["arrival_rate"]),
                rlo=pct(cell["arrival_rate_min"]),
                rhi=pct(cell["arrival_rate_max"]),
                cycles=cell["cycles"],
            )
        )
    lines += [
        "",
        "### 逐种子计数",
        "",
        "| 场景 | 方法 | 种子 | 命中 | 到达 | 绕圈 | 到达后额外代价 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for cell in per_seed:
        lines.append(
            "| {condition} | {method} | {seed} | {hit}/{q} | {arr}/{q} | {cycles} | {extra:.2f} |".format(
                condition=CONDITION_LABEL[cell["condition"]],
                method=METHOD_LABEL[cell["method"]],
                seed=cell["seed"],
                hit=cell["optimal"],
                arr=cell["arrived"],
                q=cell["queries"],
                cycles=cell["cycles"],
                extra=cell["mean_extra_cost"],
            )
        )

    edge_aware_cong = next(
        c for c in summary if c["condition"] == "congestion" and c["method"] == "edge_aware"
    )
    edge_blind_cong = next(
        c for c in summary if c["condition"] == "congestion" and c["method"] == "edge_blind"
    )
    larger_aware = next(c for c in summary if c["condition"] == "larger" and c["method"] == "edge_aware")
    larger_blind = next(c for c in summary if c["condition"] == "larger" and c["method"] == "edge_blind")

    lines += [
        "",
        "## 3 拥堵后原路线已非最优的查询",
        "",
        f"180 条配对查询中有 {len(suboptimal)} 条的原始 Dijkstra 参考路线在拥堵后代价高于新最优值。"
        "明细见 [original_route_suboptimal_68.csv](original_route_suboptimal_68.csv)（逐查询，含原路线新代价与代价差）"
        "和 [original_route_suboptimal_68.md](original_route_suboptimal_68.md)（报告附录用的表格）。",
        "",
        "| 方法 | 命中（逐种子） | 平均命中率 | 合法到达（逐种子） | 平均到达率 |",
        "| --- | --- | ---: | --- | ---: |",
    ]
    for method in METHODS:
        hits = [sum(1 for e in suboptimal if e[f"{method}_hits"][i]) for i in range(len(seeds))]
        arrs = [sum(1 for e in suboptimal if e[f"{method}_arrivals"][i]) for i in range(len(seeds))]
        n = len(suboptimal)
        lines.append(
            "| {method} | {hits} | {hit_rate} | {arrs} | {arr_rate} |".format(
                method=METHOD_LABEL[method],
                hits=" / ".join(f"{h}/{n}" for h in hits),
                hit_rate=pct(sum(hits) / (n * len(seeds))),
                arrs=" / ".join(f"{a}/{n}" for a in arrs),
                arr_rate=pct(sum(arrs) / (n * len(seeds))),
            )
        )

    lines += [
        "",
        "## 4 图表口径",
        "",
        "- 命中率：路线代价等于重算后的精确最短路代价，分母为全部查询；Dijkstra 在三种场景的各分组上恒为 100%，作为口径基准。",
        "- 合法到达率：最优到达与绕路到达之和，不含越界、断边、未到终点和绕圈失败。",
        "- 到达后额外代价：仅在合法到达的查询上取均值，先按种子计算，再对三次运行取均值；必须与到达率一起解读。",
        "- 绕圈数：`not_arrived / cycle` 的计数，三次运行相加。",
        "- 边缘情况：去边权 GNN 在拥堵配对场景到达率仍为 100.00%，但命中率只有 "
        + pct(edge_blind_cong["optimal_rate"])
        + "，额外代价 "
        + f"{edge_blind_cong['mean_extra_cost']:.2f}"
        + "，说明“能到”与“走对”在该场景下分离。",
        "- 规模外推是两种 GNN 的主要失分区：边权 GNN 命中率 "
        + pct(larger_aware["optimal_rate"])
        + "、到达率 "
        + pct(larger_aware["arrival_rate"])
        + "，绕圈 "
        + str(larger_aware["cycles"])
        + " 次；去边权 GNN 命中率 "
        + pct(larger_blind["optimal_rate"])
        + "、到达率 "
        + pct(larger_blind["arrival_rate"])
        + "。拥堵配对下边权 GNN 命中率 "
        + pct(edge_aware_cong["optimal_rate"])
        + "、到达率 "
        + pct(edge_aware_cong["arrival_rate"])
        + "。",
        "",
        "复现：在 `baseline/` 下执行 `python b_report.py`，脚本直接读取归档 ZIP 与 `formal_manifest.json`，"
        "并在写出前与 `verified_metrics.csv` 做一致性断言。",
        "",
    ]
    (out_dir / "main_results.md").write_text("\n".join(lines), encoding="utf-8")


def write_suboptimal_csv(suboptimal, seeds, out_dir):
    fields = ["pair_id", "map_id", "map_nodes", "source", "target", "new_optimal_cost",
              "original_route_cost", "gap", "original_path"]
    for method in METHODS:
        fields += [f"{method}_hits_per_seed", f"{method}_hit_count", f"{method}_arrival_count",
                   f"{method}_status_per_seed"]
    with (out_dir / "original_route_suboptimal_68.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        for entry in suboptimal:
            row = {
                "pair_id": entry["pair_id"],
                "map_id": entry["map_id"],
                "map_nodes": entry["map_nodes"],
                "source": entry["source"],
                "target": entry["target"],
                "new_optimal_cost": entry["new_optimal_cost"],
                "original_route_cost": entry["original_route_cost"],
                "gap": entry["gap"],
                "original_path": " -> ".join(str(n) for n in entry["original_path"]),
            }
            for method in METHODS:
                row[f"{method}_hits_per_seed"] = "".join(
                    "1" if hit else "0" for hit in entry[f"{method}_hits"]
                )
                row[f"{method}_hit_count"] = sum(entry[f"{method}_hits"])
                row[f"{method}_arrival_count"] = sum(entry[f"{method}_arrivals"])
                row[f"{method}_status_per_seed"] = " / ".join(entry[f"{method}_statuses"])
            writer.writerow(row)


def write_suboptimal_markdown(suboptimal, seeds, out_dir):
    blind_arrivals = sum(1 for e in suboptimal if all(e["edge_blind_arrivals"]))
    lines = [
        "# 拥堵后原参考路线已非最优的 " + str(len(suboptimal)) + " 条查询",
        "",
        "配对场景 180 条查询中，原始路况下的 Dijkstra 参考路线在拥堵后代价高于新最优值的有 "
        + str(len(suboptimal))
        + " 条。新最优代价在拥堵后的图上重算；原路线新代价把同一条参考路径放到拥堵后的边权上求值；"
        "代价差为两者之差。若原始路况存在多条并列最优路径，使用清单评测中固定回溯得到的那一条。",
        "",
        "种子顺序：" + "、".join(str(s) for s in seeds) + "。命中列格式为“三次中命中的种子数/3”。"
        "去边权 GNN 在这 "
        + str(len(suboptimal))
        + " 条上有 "
        + str(blind_arrivals)
        + " 条在三个种子上都合法到达，故只单列命中数。",
        "",
        "| # | 地图 | 节点 | 起点 → 终点 | 新最优 | 原路线新代价 | 差值 | 边权 GNN 命中 | 去边权 GNN 命中 | 边权 GNN 到达 |",
        "| ---: | --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for index, entry in enumerate(suboptimal, start=1):
        lines.append(
            "| {i} | {map_id} | {nodes} | {s} → {t} | {opt} | {old} | {gap} | {ah} | {bh} | {aa} |".format(
                i=index,
                map_id=entry["map_id"],
                nodes=entry["map_nodes"],
                s=entry["source"],
                t=entry["target"],
                opt=entry["new_optimal_cost"],
                old=entry["original_route_cost"],
                gap=entry["gap"],
                ah=f"{sum(entry['edge_aware_hits'])}/3",
                bh=f"{sum(entry['edge_blind_hits'])}/3",
                aa=f"{sum(entry['edge_aware_arrivals'])}/3",
            )
        )
    gaps = [entry["gap"] for entry in suboptimal]
    lines += [
        "",
        "代价差范围 {lo}–{hi}，均值 {mean:.2f}。".format(
            lo=min(gaps), hi=max(gaps), mean=sum(gaps) / len(gaps)
        ),
        "",
        "复现：`python b_report.py`，数据源为 `results/formal-results/formal-experiment-results.zip` 与 `formal_manifest.json`。",
        "",
    ]
    (out_dir / "original_route_suboptimal_68.md").write_text("\n".join(lines), encoding="utf-8")


def draw_chart(summary, out_dir):
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 5.0), sharey=True)
    panel_specs = (
        ("optimal_rate", "最短路线命中率", axes[0]),
        ("arrival_rate", "合法到达率", axes[1]),
    )
    positions = range(len(CONDITIONS))
    width = 0.26
    handles = []
    for key, title, ax in panel_specs:
        for offset, method in enumerate(METHODS):
            values = [
                next(c for c in summary if c["condition"] == cond and c["method"] == method)[key] * 100
                for cond in CONDITIONS
            ]
            bars = ax.bar(
                [p + (offset - 1) * width for p in positions],
                values,
                width=width,
                color=COLORS[method],
                edgecolor="white",
                linewidth=0.6,
                label=METHOD_LABEL[method],
                zorder=3,
            )
            if key == "optimal_rate":
                handles.append(bars)
            for rect, value in zip(bars, values):
                ax.text(
                    rect.get_x() + rect.get_width() / 2,
                    value + 2,
                    f"{value:.1f}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#333333",
                )
        ax.set_xticks(list(positions))
        ax.set_xticklabels([CONDITION_LABEL[c] for c in CONDITIONS], fontsize=10)
        ax.set_ylim(0, 118)
        ax.set_yticks([0, 20, 40, 60, 80, 100])
        ax.set_title(title, fontsize=12, pad=10)
        ax.grid(axis="y", linestyle="--", linewidth=0.6, color="#cccccc", zorder=0)
        ax.set_axisbelow(True)
        for spine in ("top", "right"):
            ax.spines[spine].set_visible(False)
    axes[0].set_ylabel("百分比（%）", fontsize=10)
    fig.suptitle("三种测试场景下最短路线命中率与合法到达率（三个种子均值）", fontsize=12.5, y=0.965)
    fig.legend(
        handles,
        [METHOD_LABEL[m] for m in METHODS],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9.5,
        bbox_to_anchor=(0.5, 0.0),
    )
    fig.text(
        0.5,
        0.10,
        "同分布：36/49/64 节点，30 张图   |   规模外推：100/144 节点，24 张图"
        "   |   拥堵配对：复用同分布地图，10% 道路代价 ×3",
        ha="center",
        fontsize=8.5,
        color="#555555",
    )
    fig.subplots_adjust(left=0.075, right=0.985, top=0.85, bottom=0.22, wspace=0.08)
    fig.savefig(out_dir / "hit_rate_arrival_rate.png", dpi=300)
    fig.savefig(out_dir / "hit_rate_arrival_rate.pdf")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--archive",
        type=Path,
        default=Path("results") / "formal-results" / "formal-experiment-results.zip",
    )
    parser.add_argument(
        "--verified",
        type=Path,
        default=Path("results") / "formal-results" / "verified_metrics.csv",
    )
    parser.add_argument("--manifest", type=Path, default=Path("formal_manifest.json"))
    parser.add_argument("--output-dir", type=Path, default=Path("results") / "b-report")
    args = parser.parse_args()

    rows_by_seed = load_rows(args.archive)
    per_seed, summary = aggregate(rows_by_seed)
    checked = verify_against_archive(per_seed, args.verified)
    reference = congestion_reference(args.manifest)
    suboptimal, seeds = collect_suboptimal(rows_by_seed, reference)
    if len(suboptimal) != 68:
        raise SystemExit(f"Expected 68 suboptimal queries, found {len(suboptimal)}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    write_main_table(summary, args.output_dir)
    write_main_markdown(summary, per_seed, suboptimal, seeds, checked, args.output_dir)
    write_suboptimal_csv(suboptimal, seeds, args.output_dir)
    write_suboptimal_markdown(suboptimal, seeds, args.output_dir)
    draw_chart(summary, args.output_dir)
    print(f"{len(rows_by_seed)} seeds, {checked} verified cells matched, {len(suboptimal)} suboptimal queries.")
    print(f"written to {args.output_dir}")


if __name__ == "__main__":
    main()
