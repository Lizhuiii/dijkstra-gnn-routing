"""Reproduce two shortest-path queries on a four-intersection road network."""

import argparse
import csv
import heapq
import json
from pathlib import Path


def shortest_path(graph, source, target):
    """Return (path, distance, trace) for integer nonnegative edge weights.

    The adjacency mapping includes every node, including isolated nodes.
    If no route exists, the path is empty and the distance is None.
    """
    if source not in graph or target not in graph:
        raise ValueError("Both query endpoints must be in the graph.")
    for neighbors in graph.values():
        for neighbor, weight in neighbors.items():
            if neighbor not in graph:
                raise ValueError(f"Unknown neighbor: {neighbor}")
            if type(weight) is not int or weight < 0:
                raise ValueError("Edge weights must be nonnegative integers.")

    distances = {source: 0}
    previous = {}
    queue = [(0, source)]
    trace = []

    while queue:
        cost, node = heapq.heappop(queue)
        if cost != distances[node]:
            continue
        trace.append({"event": "settle", "node": node, "distance": cost})
        if node == target:
            path = [node]
            while path[-1] != source:
                path.append(previous[path[-1]])
            return list(reversed(path)), cost, trace

        for neighbor, weight in sorted(graph[node].items()):
            old_cost = distances.get(neighbor)
            candidate = cost + weight
            if old_cost is None or candidate < old_cost:
                distances[neighbor] = candidate
                previous[neighbor] = node
                heapq.heappush(queue, (candidate, neighbor))
                trace.append(
                    {
                        "event": "relax",
                        "from": node,
                        "to": neighbor,
                        "edge_weight": weight,
                        "old_distance": old_cost,
                        "new_distance": candidate,
                    }
                )

    return [], None, trace


def four_intersection_graph(bd_weight):
    graph = {node: {} for node in "ABCD"}
    roads = (("A", "B", 2), ("A", "C", 3), ("B", "D", bd_weight), ("C", "D", 3))
    for first, second, weight in roads:
        graph[first][second] = weight
        graph[second][first] = weight
    return graph, roads


def write_examples(output_dir):
    examples = (
        ("four_nodes_base", 2, ["A", "B", "D"], 4),
        ("four_nodes_congestion", 7, ["A", "C", "D"], 6),
    )
    rows, traces = [], []
    for map_id, bd_weight, expected_path, expected_cost in examples:
        graph, roads = four_intersection_graph(bd_weight)
        path, cost, trace = shortest_path(graph, "A", "D")
        if (path, cost) != (expected_path, expected_cost):
            raise RuntimeError(f"{map_id}: unexpected route {path} at cost {cost}")
        if sum(graph[first][second] for first, second in zip(path, path[1:])) != cost:
            raise RuntimeError(f"{map_id}: route weight and solver distance differ")
        rows.append(
            {
                "map_id": map_id,
                "source": "A",
                "target": "D",
                "method": "dijkstra",
                "path": " -> ".join(path),
                "optimal_cost": cost,
                "status": "optimal",
            }
        )
        traces.append(
            {
                "map_id": map_id,
                "roads": [{"u": u, "v": v, "weight": weight} for u, v, weight in roads],
                "source": "A",
                "target": "D",
                "path": path,
                "optimal_cost": cost,
                "events": trace,
            }
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "sample_results.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "sample_trace.json").write_text(
        json.dumps(traces, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=Path("output"))
    args = parser.parse_args()
    for row in write_examples(args.output_dir):
        print(f"{row['map_id']}: {row['path']} | cost={row['optimal_cost']}")


if __name__ == "__main__":
    main()
