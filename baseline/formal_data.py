"""Create fixed map and query manifests, and materialize training data."""

import csv
import hashlib
import json
import random
from pathlib import Path

from dijkstra_baseline import recover_path
from routing_data import generate_graph, label_target


FORMAL_COUNTS = {"train": {6: 27, 7: 27, 8: 26},
                 "validation": {6: 7, 7: 7, 8: 6},
                 "in_distribution": {6: 10, 7: 10, 8: 10},
                 "larger": {10: 12, 12: 12}}
DEVELOPMENT_COUNTS = {"train": {6: 1}, "validation": {7: 1},
                      "in_distribution": {8: 1}, "larger": {10: 1}}
TRAINING = {"epochs": 60, "hidden": 32, "rounds": 10, "batch_size": 8,
            "eval_every": 5, "learning_rate": 0.003}


def edge_list(graph):
    return [[u, v, weight] for u, neighbors in sorted(graph.items())
            for v, weight in sorted(neighbors.items()) if u < v]


def graph_digest(graph):
    payload = json.dumps([len(graph), edge_list(graph)], separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def build_manifest(development=False):
    counts = DEVELOPMENT_COUNTS if development else FORMAL_COUNTS
    seed_base = 500_000_000 if development else 400_000_000
    records = []
    for split_number, (split, sides) in enumerate(counts.items(), start=1):
        for side, count in sides.items():
            for index in range(count):
                seed = seed_base + split_number * 100_000 + side * 1000 + index
                graph = generate_graph(side, seed)
                rng = random.Random(seed + 10_000)
                endpoints = {}
                for target in sorted(rng.sample(list(graph), 3)):
                    endpoints[str(target)] = sorted(rng.sample([u for u in graph if u != target], 2))
                record = {"map_id": f"grid-{side}-{seed}", "seed": seed, "side": side,
                          "split": split, "sha256": graph_digest(graph), "endpoints": endpoints}
                if split == "in_distribution":
                    edges = edge_list(graph)
                    count_changed = (len(edges) + 9) // 10
                    chosen = random.Random(seed + 20_000).sample(edges, count_changed)
                    record["congestion_edges"] = sorted(
                        [u, v, weight, 3 * weight] for u, v, weight in chosen
                    )
                records.append(record)
    training = dict(TRAINING)
    if development:
        training.update(epochs=2, hidden=8, rounds=3, eval_every=1)
    return {"version": 1, "kind": "development" if development else "formal",
            "training_seeds": [20261214] if development else [20261214, 20261215, 20261216],
            "training": training, "maps": records}


def write_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def write_jsonl(path, records):
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for record in records:
            handle.write(json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n")


def read_manifest(path):
    manifest = json.loads(path.read_text(encoding="utf-8"))
    if manifest["version"] != 1 or manifest["kind"] not in ("development", "formal"):
        raise ValueError("Unrecognized experiment manifest.")
    return manifest


def materialize_graph(record):
    graph = generate_graph(record["side"], record["seed"])
    if graph_digest(graph) != record["sha256"]:
        raise ValueError(f"Road graph checksum mismatch for {record['map_id']}.")
    return graph


def training_data(manifest, folder):
    """Write the existing pilot trainer's input format; omit test maps."""
    folder.mkdir()
    graphs, labels, sources = [], [], []
    for record in manifest["maps"]:
        split = record["split"]
        if split not in ("train", "validation"):
            continue
        graph = materialize_graph(record)
        map_id = record["map_id"]
        graphs.append({"map_id": map_id, "split": split, "node_count": len(graph),
                       "edges": edge_list(graph)})
        for target_text, start_nodes in record["endpoints"].items():
            target = int(target_text)
            _, _, node_labels = label_target(graph, target)
            labels.append({"map_id": map_id, "split": split, "target": target, "labels": node_labels})
            sources.extend({"map_id": map_id, "split": split, "source": source, "target": target}
                           for source in start_nodes)
    write_jsonl(folder / "pilot_graphs.jsonl", graphs)
    write_jsonl(folder / "pilot_labels.jsonl", labels)
    with (folder / "pilot_scores.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["map_id", "split", "source", "target"])
        writer.writeheader()
        writer.writerows(sources)


def test_cases(manifest):
    """Yield paired clean and congestion cases and disjoint larger graphs."""
    for record in manifest["maps"]:
        if record["split"] not in ("in_distribution", "larger"):
            continue
        clean = materialize_graph(record)
        conditions = [(record["split"], clean)]
        if record["split"] == "in_distribution":
            congested = {u: dict(neighbors) for u, neighbors in clean.items()}
            for u, v, original, increased in record["congestion_edges"]:
                if clean[u][v] != original or increased != 3 * original:
                    raise ValueError(f"Invalid congestion edge for {record['map_id']}.")
                congested[u][v] = congested[v][u] = increased
            conditions.append(("congestion", congested))
        for target_text, sources in record["endpoints"].items():
            target = int(target_text)
            clean_dist, clean_prev, clean_labels = label_target(clean, target)
            for condition, graph in conditions:
                if condition == "congestion":
                    distances, previous, labels = label_target(graph, target)
                else:
                    distances, previous, labels = clean_dist, clean_prev, clean_labels
                reference = {}
                for source in sources:
                    path = list(reversed(recover_path(target, source, distances, previous)))
                    clean_path = list(reversed(recover_path(target, source, clean_dist, clean_prev)))
                    old_cost = sum(graph[u][v] for u, v in zip(clean_path, clean_path[1:]))
                    reference[source] = {"condition": condition,
                                         "pair_id": f"{record['map_id']}:{source}:{target}",
                                         "optimal_cost": distances[source],
                                         "optimal_path": path,
                                         "original_route_now_suboptimal":
                                             old_cost > distances[source] if condition == "congestion" else None}
                yield record, graph, target, sources, labels, reference


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--development", action="store_true")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Manifest output already exists. Use a new path.")
    write_json(args.output, build_manifest(args.development))
