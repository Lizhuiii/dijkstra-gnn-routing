"""Train matched edge-aware and edge-blind routing GNNs on the CPU pilot data."""

import argparse
import csv
import json
import platform
import random
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter

import torch
from torch import nn

from routing_data import score_path


@dataclass
class Query:
    map_id: str
    target: int
    graph: dict
    labels: dict
    sources: list


def read_jsonl(path):
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def load_queries(path):
    graph_records = read_jsonl(path / "pilot_graphs.jsonl")
    graphs = {
        record["map_id"]: {u: {} for u in range(record["node_count"])}
        for record in graph_records if record["split"] in ("train", "validation")
    }
    for record in graph_records:
        graph = graphs.get(record["map_id"])
        if graph is not None:
            for u, v, weight in record["edges"]:
                graph[u][v] = graph[v][u] = weight
    sources = {}
    with (path / "pilot_scores.csv").open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["split"] in ("train", "validation"):
                key = row["map_id"], int(row["target"])
                sources.setdefault(key, []).append(int(row["source"]))
    queries = {"train": [], "validation": []}
    for row in read_jsonl(path / "pilot_labels.jsonl"):
        split = row["split"]
        if split in queries:
            key = row["map_id"], row["target"]
            queries[split].append(
                Query(*key, graphs[key[0]], {x["node"]: x for x in row["labels"]}, sources[key])
            )
    return queries


@dataclass
class Batch:
    queries: list
    offsets: list
    flag: torch.Tensor
    src: torch.Tensor
    dst: torch.Tensor
    weight: torch.Tensor
    labeled_nodes: torch.Tensor
    acceptable: torch.Tensor


def pack(queries, device):
    offsets, flags, src, dst, weights, labeled_nodes, acceptable = [], [], [], [], [], [], []
    for query in queries:
        offset = len(flags)
        offsets.append(offset)
        for node, neighbors in query.graph.items():
            flags.append([float(node == query.target)])
            label = query.labels.get(node)
            valid = set(label["optimal_next_hops"]) if label is not None else set()
            if label is not None:
                labeled_nodes.append(offset + node)
            for neighbor, weight in sorted(neighbors.items()):
                src.append(offset + node)
                dst.append(offset + neighbor)
                weights.append([weight / 9.0])
                acceptable.append(neighbor in valid)
    return Batch(
        queries, offsets,
        torch.tensor(flags, dtype=torch.float32, device=device),
        torch.tensor(src, dtype=torch.long, device=device),
        torch.tensor(dst, dtype=torch.long, device=device),
        torch.tensor(weights, dtype=torch.float32, device=device),
        torch.tensor(labeled_nodes, dtype=torch.long, device=device),
        torch.tensor(acceptable, dtype=torch.bool, device=device),
    )


class RoutingGNN(nn.Module):
    def __init__(self, hidden, rounds):
        super().__init__()
        self.rounds = rounds
        self.node_input = nn.Linear(1, hidden)
        self.message = nn.Sequential(nn.Linear(hidden + 1, hidden), nn.ReLU(),
                                     nn.Linear(hidden, hidden))
        self.update = nn.GRUCell(hidden + 1, hidden)
        self.edge_score = nn.Sequential(nn.Linear(2 * hidden + 1, hidden), nn.ReLU(),
                                        nn.Linear(hidden, 1))

    def forward(self, batch, use_weight):
        weight = batch.weight if use_weight else torch.zeros_like(batch.weight)
        state = self.node_input(batch.flag)
        for _ in range(self.rounds):
            messages = self.message(torch.cat((state[batch.dst], weight), dim=1))
            incoming = torch.zeros_like(state).index_add(0, batch.src, messages)
            state = self.update(torch.cat((incoming, batch.flag), dim=1), state)
        attributes = torch.cat((state[batch.src], state[batch.dst], weight), dim=1)
        return self.edge_score(attributes).squeeze(1)


def routing_loss(logits, batch):
    # The target has no next-hop label. Apply the loss only at labeled nodes.
    maximum = logits.new_full((len(batch.flag),), float("-inf"))
    maximum.scatter_reduce_(0, batch.src, logits.detach(), reduce="amax")
    exp_scores = (logits - maximum[batch.src]).exp()
    all_mass = logits.new_zeros(len(batch.flag)).index_add(0, batch.src, exp_scores)
    valid_mass = logits.new_zeros(len(batch.flag)).index_add(
        0, batch.src[batch.acceptable], exp_scores[batch.acceptable]
    )
    nodes = batch.labeled_nodes
    floor = torch.finfo(logits.dtype).tiny
    return (all_mass[nodes].log() - valid_mass[nodes].clamp_min(floor).log()).mean()


def decode(ranking, source, target):
    path, steps, seen = [source], [], {source}
    while path[-1] != target:
        node = path[-1]
        options = ranking[node]
        if not options:
            break
        next_node, _ = options[0]
        steps.append({"node": node, "chosen": next_node, "candidate_logits": options})
        path.append(next_node)
        if next_node in seen:
            break
        seen.add(next_node)
    return path, steps


@torch.no_grad()
def evaluate(model, queries, use_weight, device):
    model.eval()
    batch = pack(queries, device)
    logits = model(batch, use_weight)
    per_node = [[] for _ in range(len(batch.flag))]
    for src, dst, value in zip(batch.src.tolist(), batch.dst.tolist(), logits.tolist()):
        per_node[src].append((dst, value))
    routes, labeled, next_hits = [], 0, 0
    for query, offset in zip(queries, batch.offsets):
        ranking = {
            node: sorted(
                ((dst - offset, value) for dst, value in per_node[offset + node]),
                key=lambda x: (-x[1], x[0]),
            ) for node in query.graph
        }
        for node, label in query.labels.items():
            labeled += 1
            next_hits += ranking[node][0][0] in label["optimal_next_hops"]
        for source in query.sources:
            path, steps = decode(ranking, source, query.target)
            optimal_cost = query.labels[source]["optimal_cost"]
            verdict = score_path(query.graph, source, query.target, path, optimal_cost)
            routes.append({
                "map_id": query.map_id, "source": source, "target": query.target,
                "optimal_cost": optimal_cost, "path": path, **verdict, "steps": steps,
            })
    optimal = sum(row["status"] == "optimal" for row in routes)
    arrived = [row for row in routes if row["status"] != "not_arrived"]
    failures = {}
    for row in routes:
        reason = row["failure_reason"]
        if reason:
            failures[reason] = failures.get(reason, 0) + 1
    stats = {
        "route_queries": len(routes), "optimal_routes": optimal,
        "arrived_routes": len(arrived), "optimal_rate": optimal / len(routes),
        "arrival_rate": len(arrived) / len(routes),
        "mean_extra_cost_among_arrivals": mean(r["extra_cost"] for r in arrived) if arrived else None,
        "labeled_nodes": labeled, "next_hop_hits": next_hits,
        "next_hop_accuracy": next_hits / labeled, "failures": failures,
    }
    return stats, routes


def train_variant(name, train, evaluation, config, device):
    use_weight = name == "edge_aware"
    torch.manual_seed(config.seed)
    order = random.Random(config.seed)
    model = RoutingGNN(config.hidden, config.rounds).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.learning_rate)
    indices = list(range(len(train)))
    history = []

    start_time = perf_counter()
    best_rank, best_epoch, best_state = None, None, None
    best_stats, best_routes = None, None
    for epoch in range(1, config.epochs + 1):
        model.train()
        order.shuffle(indices)
        losses = []
        for offset in range(0, len(indices), config.batch_size):
            rows = [train[i] for i in indices[offset : offset + config.batch_size]]
            batch = pack(rows, device)
            optimizer.zero_grad()
            loss = routing_loss(model(batch, use_weight), batch)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        if epoch == 1 or epoch % config.eval_every == 0 or epoch == config.epochs:
            stats, routes = evaluate(model, evaluation, use_weight, device)
            history.append({"epoch": epoch, "loss": mean(losses), **stats})
            rank = (stats["optimal_routes"], stats["arrived_routes"], stats["next_hop_hits"])
            if best_rank is None or rank > best_rank:
                best_rank, best_epoch = rank, epoch
                best_stats, best_routes = stats, routes
                best_state = {key: value.detach().cpu().clone()
                              for key, value in model.state_dict().items()}
        if epoch == 1 or epoch % 20 == 0 or epoch == config.epochs:
            print(f"{name} epoch {epoch}/{config.epochs} loss {mean(losses):.4f}", flush=True)
    return {
        "variant": name, "selected_epoch": best_epoch, "seconds_with_evaluation": perf_counter() - start_time,
        **best_stats, "history": history,
    }, best_routes, best_state


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--mode", choices=("smoke", "validation"), default="validation")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--seed", type=int, default=20261214)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--rounds", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--eval-every", type=int, default=5)
    parser.add_argument("--learning-rate", type=float, default=0.003)
    config = parser.parse_args()
    if min(config.epochs, config.hidden, config.rounds, config.batch_size, config.eval_every) < 1:
        parser.error("Epochs, hidden size, rounds, batch size and evaluation interval must be positive.")
    device = torch.device(config.device)
    if device.type not in ("cpu", "cuda"):
        parser.error("Use cpu or cuda for this pilot.")
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable. Check the server PyTorch environment.")
    torch.set_num_threads(1)
    queries = load_queries(config.data_dir)
    train = queries["train"]
    if config.mode == "smoke":
        small_maps = list(dict.fromkeys(q.map_id for q in train))[:2]
        train = [q for q in train if q.map_id in small_maps]
        evaluation = train
    else:
        evaluation = queries["validation"]
    config.output_dir.mkdir(parents=True, exist_ok=False)
    report = {
        "mode": config.mode, "device": str(device), "torch": str(torch.__version__),
        "python": platform.python_version(),
        "gpu": torch.cuda.get_device_name(device) if device.type == "cuda" else None,
        "seed": config.seed, "epochs": config.epochs, "hidden": config.hidden,
        "rounds": config.rounds, "batch_size": config.batch_size, "eval_every": config.eval_every,
        "learning_rate": config.learning_rate,
        "training_maps": sorted({q.map_id for q in train}),
        "evaluation_maps": sorted({q.map_id for q in evaluation}),
        "checkpoint_rule": "most optimal routes, then arrivals, then next-hop hits; earliest tie",
        "variants": [],
    }
    for name in ("edge_aware", "edge_blind"):
        stats, routes, state = train_variant(name, train, evaluation, config, device)
        report["variants"].append(stats)
        with (config.output_dir / f"{name}_routes.jsonl").open("w", encoding="utf-8") as handle:
            for row in routes:
                handle.write(json.dumps(row, allow_nan=False) + "\n")
        torch.save(state, config.output_dir / f"{name}.pt")
    (config.output_dir / "summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )


if __name__ == "__main__":
    main()
