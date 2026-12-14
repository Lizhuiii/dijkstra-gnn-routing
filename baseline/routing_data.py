"""Build an auditable CPU pilot dataset for shortest-path learning."""

import argparse
import csv
import hashlib
import json
import random
from pathlib import Path

from dijkstra_baseline import dijkstra_search, recover_path


BASE_SEED = 20261214
SPLIT_BY_SIDE = {6: (6, 1, 1), 7: (5, 2, 1), 8: (5, 1, 2)}
SPLITS = ("train", "validation", "test")


def generate_graph(side, seed):
    """Build a connected undirected grid with optional local diagonals."""
    rng = random.Random(seed)
    graph = {i: {} for i in range(side * side)}
    for row in range(side):
        for col in range(side):
            node = row * side + col
            neighbors = []
            if row + 1 < side:
                neighbors.append((node + side, 1))
            if col + 1 < side:
                neighbors.append((node + 1, 1))
            if row + 1 < side:
                for offset in (-1, 1):
                    if 0 <= col + offset < side and rng.random() < 0.25:
                        neighbors.append((node + side + offset, 2))
            for neighbor, minimum in neighbors:
                weight = rng.randint(minimum, 9)
                graph[node][neighbor] = graph[neighbor][node] = weight
    return graph


def graph_records():
    for side, counts in SPLIT_BY_SIDE.items():
        seeds = list(range(BASE_SEED + side * 100, BASE_SEED + side * 100 + sum(counts)))
        random.Random(BASE_SEED + side).shuffle(seeds)
        start = 0
        for split, count in zip(SPLITS, counts):
            for seed in seeds[start : start + count]:
                graph = generate_graph(side, seed)
                edges = [
                    [u, v, weight]
                    for u, neighbors in graph.items()
                    for v, weight in sorted(neighbors.items())
                    if u < v
                ]
                fingerprint = hashlib.sha256(
                    json.dumps([len(graph), edges], separators=(",", ":")).encode("utf-8")
                ).hexdigest()
                yield {
                    "map_id": f"grid-{side}-{seed}",
                    "seed": seed,
                    "split": split,
                    "side": side,
                    "node_count": len(graph),
                    "fingerprint": fingerprint,
                    "edges": edges,
                }, graph
            start += count


def label_target(graph, target):
    """Return exact distances and acceptable first moves on an undirected graph."""
    distances, previous, _ = dijkstra_search(graph, target)
    labels = []
    for node in graph:
        if node == target or node not in distances:
            continue
        next_hops = sorted(
            neighbor for neighbor, weight in graph[node].items()
            if neighbor in distances and weight + distances[neighbor] == distances[node]
        )
        labels.append(
            {"node": node, "optimal_cost": distances[node], "optimal_next_hops": next_hops}
        )
    return distances, previous, labels


def score_path(graph, source, target, path, optimal_cost):
    """Score a proposed route for a query with a known finite optimum."""
    if source not in graph or target not in graph:
        raise ValueError("Both query endpoints must be in the graph.")
    if type(optimal_cost) is not int or optimal_cost < 0:
        raise ValueError("The known optimum must be a nonnegative integer.")
    if not path or path[0] != source:
        return score("not_arrived", "missing_or_wrong_start")
    seen = {source}
    cost = 0
    for first, second in zip(path, path[1:]):
        if first == target:
            return score("not_arrived", "continues_after_target")
        if second not in graph[first]:
            return score("not_arrived", "missing_edge")
        if second in seen:
            return score("not_arrived", "cycle")
        cost += graph[first][second]
        seen.add(second)
    if path[-1] != target:
        return score("not_arrived", "stops_before_target")
    if cost < optimal_cost:
        raise ValueError("Candidate cost is lower than the supplied optimum.")
    return score(
        "optimal" if cost == optimal_cost else "suboptimal",
        "",
        cost,
        cost - optimal_cost,
    )


def score(status, failure_reason, route_cost=None, extra_cost=None):
    return {
        "status": status,
        "failure_reason": failure_reason,
        "route_cost": route_cost,
        "extra_cost": extra_cost,
    }


def example_records():
    graphs, labels, results = [], [], []
    for record, graph in graph_records():
        graphs.append(record)
        rng = random.Random(record["seed"] + 10_000)
        for target in sorted(rng.sample(list(graph), 3)):
            distances, previous, target_labels = label_target(graph, target)
            labels.append({"map_id": record["map_id"], "split": record["split"],
                           "target": target, "labels": target_labels})
            sources = rng.sample([i for i in graph if i != target], 2)
            for source in sorted(sources):
                path = list(reversed(recover_path(target, source, distances, previous)))
                verdict = score_path(graph, source, target, path, distances[source])
                if verdict["status"] != "optimal":
                    raise RuntimeError(f"Reference path failed on {record['map_id']}.")
                results.append(
                    {
                        "map_id": record["map_id"],
                        "seed": record["seed"],
                        "split": record["split"],
                        "source": source,
                        "target": target,
                        "method": "dijkstra",
                        "path": " -> ".join(map(str, path)),
                        "optimal_cost": distances[source],
                        **verdict,
                    }
                )
    if len({g["fingerprint"] for g in graphs}) != len(graphs):
        raise RuntimeError("Duplicate graph fingerprint.")
    return graphs, labels, results


def write_examples(output_dir):
    graphs, labels, results = example_records()
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in (("pilot_graphs.jsonl", graphs), ("pilot_labels.jsonl", labels)):
        with (output_dir / name).open("w", encoding="utf-8", newline="\n") as handle:
            for row in rows:
                handle.write(json.dumps(row, separators=(",", ":")) + "\n")
    with (output_dir / "pilot_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
    print(f"{len(graphs)} maps, {len(labels)} map-target label sets, {len(results)} scored routes.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("pilot_output"))
    args = parser.parse_args()
    write_examples(args.output_dir)


if __name__ == "__main__":
    main()
