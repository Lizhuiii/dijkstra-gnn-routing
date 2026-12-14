"""Run one fixed-seed experiment and retain complete route decisions."""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import itertools
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys

import torch

from formal_data import read_manifest, test_cases, training_data, write_json, write_jsonl
from gnn_pilot import Query, RoutingGNN, evaluate
from routing_data import score_path


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def checkpoint_summary(manifest, weights, seed):
    summary = json.loads((weights / "summary.json").read_text(encoding="utf-8"))
    if summary["mode"] != "validation" or summary["seed"] != seed:
        raise ValueError("Checkpoint seed or mode does not match the manifest.")
    for key, value in manifest["training"].items():
        if summary[key] != value:
            raise ValueError(f"Checkpoint setting differs: {key}.")
    for split, key in (("train", "training_maps"), ("validation", "evaluation_maps")):
        expected = sorted(r["map_id"] for r in manifest["maps"] if r["split"] == split)
        if summary[key] != expected:
            raise ValueError(f"Checkpoint maps differ for {split}.")
    return summary


def batches(items, size):
    source = iter(items)
    while batch := list(itertools.islice(source, size)):
        yield batch


def evaluate_checkpoints(manifest, weights, seed, device):
    summary = checkpoint_summary(manifest, weights, seed)
    models = {}
    for name in ("edge_aware", "edge_blind"):
        model = RoutingGNN(summary["hidden"], summary["rounds"]).to(device)
        model.load_state_dict(torch.load(weights / f"{name}.pt", weights_only=True, map_location=device))
        models[name] = model
    for block in batches(test_cases(manifest), 8):
        queries, metadata = [], []
        for record, graph, target, sources, labels, reference in block:
            # Distinct adjacent cases share the physical map ID but have different edge weights.
            condition = next(iter(reference.values()))["condition"]
            case_id = f"{record['map_id']}:{condition}"
            by_node = {label["node"]: label for label in labels}
            queries.append(Query(case_id, target, graph, by_node, sources))
            for source in sources:
                context = {"seed": seed, "map_id": record["map_id"], "map_nodes": len(graph),
                           "source": source, "target": target, **reference[source]}
                metadata.append((case_id, context, graph, by_node))
                path = context["optimal_path"]
                verdict = score_path(graph, source, target, path, context["optimal_cost"])
                if verdict["status"] != "optimal":
                    raise RuntimeError("Dijkstra route failed scoring.")
                yield {**context, "method": "dijkstra", "path": path, **verdict}
        for name, model in models.items():
            _, routes = evaluate(model, queries, name == "edge_aware", device)
            for route, (case_id, context, graph, labels) in zip(routes, metadata, strict=True):
                received = route["map_id"], route["source"], route["target"]
                expected = case_id, context["source"], context["target"]
                if received != expected or route["optimal_cost"] != context["optimal_cost"]:
                    raise RuntimeError("Predicted and reference query order differs.")
                steps = route.pop("steps")
                for step in steps:
                    node = step["node"]
                    step["optimal_next_hops"] = labels[node]["optimal_next_hops"]
                    step["candidate_edge_weights"] = [graph[node][v] for v, _ in step["candidate_logits"]]
                route.pop("map_id")
                yield {**context, "method": name, **route, "steps": steps}


def group_stats(rows):
    stages = []
    for condition in ("in_distribution", "larger", "congestion"):
        for method in ("dijkstra", "edge_aware", "edge_blind"):
            condition_rows = [r for r in rows if r["condition"] == condition and r["method"] == method]
            groups = [("all", condition_rows)]
            if condition == "congestion":
                groups.append(("original_route_now_suboptimal",
                               [r for r in condition_rows if r["original_route_now_suboptimal"]]))
            for group, items in groups:
                optimal = sum(r["status"] == "optimal" for r in items)
                arrived = [r for r in items if r["status"] != "not_arrived"]
                stages.append({
                    "condition": condition, "method": method, "group": group,
                    "queries": len(items), "optimal": optimal, "arrived": len(arrived),
                    "optimal_rate": optimal / len(items) if items else None,
                    "arrival_rate": len(arrived) / len(items) if items else None,
                    "failures": dict(Counter(r["failure_reason"] for r in items if r["failure_reason"])),
                    "mean_extra_cost_among_arrivals":
                        mean(r["extra_cost"] for r in arrived) if arrived else None,
                })
    return stages


def run_test(manifest, manifest_path, weights, seed, device, destination):
    rows = list(evaluate_checkpoints(manifest, weights, seed, device))
    path_counts = Counter((r["condition"], r["method"]) for r in rows)
    for condition, split in (("in_distribution", "in_distribution"), ("larger", "larger"),
                             ("congestion", "in_distribution")):
        expected = sum(len(sources) for r in manifest["maps"] if r["split"] == split
                       for sources in r["endpoints"].values())
        if any(path_counts[condition, method] != expected for method in ("dijkstra", "edge_aware", "edge_blind")):
            raise RuntimeError(f"Coverage mismatch for {condition}.")
    destination.mkdir()
    write_jsonl(destination / "routes.jsonl", rows)
    fields = ["seed", "condition", "pair_id", "map_id", "map_nodes", "source", "target",
              "method", "status", "failure_reason", "optimal_cost", "route_cost",
              "extra_cost", "original_route_now_suboptimal", "path", "optimal_path"]
    with (destination / "routes.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, **{f: " -> ".join(map(str, row[f]))
                                      for f in ("path", "optimal_path")}})
    write_json(destination / "summary.json", {
        "kind": manifest["kind"], "seed": seed, "manifest_sha256": digest(manifest_path),
        "checkpoint_sha256": {n: digest(weights / f"{n}.pt") for n in ("edge_aware", "edge_blind")},
        "device": str(device), "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "torch": str(torch.__version__), "route_rows": len(rows), "groups": group_stats(rows),
    })
    print(f"Recorded {len(rows)} routes in {destination}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = read_manifest(args.manifest)
    if args.seed not in manifest["training_seeds"]:
        parser.error("Training seed is not listed in the manifest.")
    device = torch.device(args.device)
    if device.type not in ("cpu", "cuda") or (device.type == "cuda" and not torch.cuda.is_available()):
        parser.error("Select an available CPU or CUDA device.")
    torch.set_num_threads(1)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    data = args.output_dir / "training_data"
    weights = args.output_dir / "training_run"
    training_data(manifest, data)
    command = [sys.executable, str(Path(__file__).with_name("gnn_pilot.py")),
               "--data-dir", str(data), "--output-dir", str(weights),
               "--device", args.device, "--mode", "validation", "--seed", str(args.seed)]
    for key, value in manifest["training"].items():
        command.extend((f"--{key.replace('_', '-')}", str(value)))
    subprocess.run(command, check=True)
    run_test(manifest, args.manifest, weights, args.seed, device, args.output_dir / "evaluation")


if __name__ == "__main__":
    main()
