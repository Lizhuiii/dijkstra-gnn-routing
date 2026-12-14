import argparse
import csv
import json
import platform
from pathlib import Path

import torch

from dijkstra_baseline import dijkstra_search, recover_path
from gnn_pilot import Query, RoutingGNN, decode, pack
from routing_data import score_path


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_test_queries(path):
    graph_records = read_jsonl(path / "pilot_graphs.jsonl")
    graphs = {}
    for record in graph_records:
        if record["split"] != "test":
            continue
        graph = {node: {} for node in range(record["node_count"])}
        for u, v, weight in record["edges"]:
            graph[u][v] = weight
            graph[v][u] = weight
        graphs[record["map_id"]] = graph

    sources = {}
    with (path / "pilot_scores.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] == "test":
                sources.setdefault((row["map_id"], int(row["target"])), []).append(int(row["source"]))

    queries = []
    for row in read_jsonl(path / "pilot_labels.jsonl"):
        if row["split"] != "test":
            continue
        key = row["map_id"], row["target"]
        queries.append(Query(*key, graphs[key[0]], {item["node"]: item for item in row["labels"]}, sources[key]))
    return graphs, queries


def gnn_routes(model, queries, use_weight, device):
    model.eval()
    batch = pack(queries, device)
    with torch.no_grad():
        logits = model(batch, use_weight)

    per_node = [[] for _ in range(len(batch.flag))]
    for src, dst, value in zip(batch.src.tolist(), batch.dst.tolist(), logits.tolist()):
        per_node[src].append((dst, value))

    routes = []
    for query, offset in zip(queries, batch.offsets):
        ranking = {}
        for node in query.graph:
            ranking[node] = sorted(
                ((dst - offset, value) for dst, value in per_node[offset + node]),
                key=lambda item: (-item[1], item[0]),
            )
        for source in query.sources:
            path, steps = decode(ranking, source, query.target)
            optimal_cost = query.labels[source]["optimal_cost"]
            verdict = score_path(query.graph, source, query.target, path, optimal_cost)
            routes.append({
                "map_id": query.map_id,
                "source": source,
                "target": query.target,
                "optimal_cost": optimal_cost,
                "path": " -> ".join(map(str, path)),
                "status": verdict["status"],
                "failure_reason": verdict["failure_reason"],
                "route_cost": verdict["route_cost"],
                "extra_cost": verdict["extra_cost"],
                "steps": steps,
            })
    return routes


def dijkstra_routes(graphs, queries):
    routes = []
    for query in queries:
        graph = query.graph
        for source in query.sources:
            distances, previous, _ = dijkstra_search(graph, source, query.target)
            path = [] if query.target not in distances else recover_path(source, query.target, distances, previous)
            optimal_cost = query.labels[source]["optimal_cost"]
            verdict = score_path(graph, source, query.target, path, optimal_cost)
            routes.append({
                "map_id": query.map_id,
                "source": source,
                "target": query.target,
                "optimal_cost": optimal_cost,
                "path": " -> ".join(map(str, path)),
                "status": verdict["status"],
                "failure_reason": verdict["failure_reason"],
                "route_cost": verdict["route_cost"],
                "extra_cost": verdict["extra_cost"],
            })
    return routes


def summarize(rows):
    optimal = sum(row["status"] == "optimal" for row in rows)
    arrived = sum(row["status"] != "not_arrived" for row in rows)
    failures = {}
    for row in rows:
        if row["failure_reason"]:
            failures[row["failure_reason"]] = failures.get(row["failure_reason"], 0) + 1
    return {
        "route_queries": len(rows),
        "optimal_routes": optimal,
        "arrived_routes": arrived,
        "failures": failures,
    }


def main():
    parser = argparse.ArgumentParser(description="Stage 4 independent test evaluation for the pilot GNN weights.")
    parser.add_argument("--weights-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    device = torch.device("cpu")
    torch.set_num_threads(1)
    summary_path = args.weights_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))

    _, queries = load_test_queries(args.data_dir)
    test_maps = sorted({query.map_id for query in queries})
    test_route_count = sum(len(query.sources) for query in queries)
    if len(test_maps) != 4 or test_route_count != 24:
        raise RuntimeError(f"Expected 4 test maps and 24 test routes, got {len(test_maps)} maps and {test_route_count} routes.")

    dijkstra = dijkstra_routes({query.map_id: query.graph for query in queries}, queries)

    edge_aware = RoutingGNN(summary["hidden"], summary["rounds"]).to(device)
    edge_aware.load_state_dict(torch.load(args.weights_dir / "edge_aware.pt", map_location="cpu", weights_only=True))
    edge_aware_routes = gnn_routes(edge_aware, queries, True, device)

    edge_blind = RoutingGNN(summary["hidden"], summary["rounds"]).to(device)
    edge_blind.load_state_dict(torch.load(args.weights_dir / "edge_blind.pt", map_location="cpu", weights_only=True))
    edge_blind_routes = gnn_routes(edge_blind, queries, False, device)

    args.output_dir.mkdir(parents=False, exist_ok=False)

    endpoint_keys = lambda rows: [(row["map_id"], row["source"], row["target"] ) for row in rows]
    dijkstra_keys = endpoint_keys(dijkstra)
    if endpoint_keys(edge_aware_routes) != dijkstra_keys or endpoint_keys(edge_blind_routes) != dijkstra_keys:
        raise RuntimeError("The three methods do not have the same test endpoint list.")
    if len(dijkstra) != 24:
        raise RuntimeError(f"Expected 24 Dijkstra records, got {len(dijkstra)}.")

    fieldnames = ["map_id", "source", "target", "method", "path", "optimal_cost", "status", "failure_reason", "route_cost", "extra_cost"]
    csv_rows = []
    for method, rows in (("dijkstra", dijkstra), ("edge_aware_gnn", edge_aware_routes), ("edge_blind_gnn", edge_blind_routes)):
        for row in rows:
            csv_rows.append({"method": method, **row})

    with (args.output_dir / "test_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, lineterminator="\n", extrasaction="ignore")
        writer.writeheader()
        writer.writerows(csv_rows)

    report = {
        "stage": "阶段 4 验证集预实验流程验收",
        "device": "cpu",
        "torch": torch.__version__,
        "python": platform.python_version(),
        "weights_dir": str(args.weights_dir.resolve()),
        "source_summary": str(summary_path.resolve()),
        "test_maps": test_maps,
        "test_query_count": len(dijkstra),
        "edge_aware_selected_epoch": next(v["selected_epoch"] for v in summary["variants"] if v["variant"] == "edge_aware"),
        "edge_blind_selected_epoch": next(v["selected_epoch"] for v in summary["variants"] if v["variant"] == "edge_blind"),
        "methods": {
            "dijkstra": summarize(dijkstra),
            "edge_aware_gnn": summarize(edge_aware_routes),
            "edge_blind_gnn": summarize(edge_blind_routes),
        },
        "csv_records": len(csv_rows),
    }
    (args.output_dir / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
