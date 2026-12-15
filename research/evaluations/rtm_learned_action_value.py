"""Learn the expected value of a candidate intervention with the same frozen reader."""

import argparse
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from statistics import mean
import sys

import numpy as np
from safetensors.torch import load_file
import torch
from torch import nn

from rtm_connected_acquisition import load as load_reader
import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_multi_field_memory import FIELDS, WIDTH, canonical_observations, save_model
import rtm_six_field_acquisition as trial

RUN, UPDATES, SEED = 575, 600, 57501
resolve = partial(trial.provider, namespace=trial.VALUE_NAMESPACE)


def features(reader, points, outcomes, queries, actions, device):
    packed = canonical_observations(points, outcomes, queries, actions)
    matrix = torch.from_numpy(packed).to(device)
    with torch.no_grad():
        summary = reader.represent(matrix[:, :-1])
    mask = (matrix[:, -1, None] >> torch.arange(FIELDS, device=device)) & 1
    return torch.cat((summary, mask.to(summary)), dim=-1)


class Planner(nn.Module):
    def __init__(self, reader):
        super().__init__()
        self.reader = reader.eval().requires_grad_(False)
        self.value = nn.Sequential(nn.Linear(WIDTH + FIELDS, WIDTH), nn.GELU(), nn.Linear(WIDTH, 1))

    def forward(self, inputs):
        return .25 * self.value(inputs).squeeze(-1).sigmoid()

    @torch.no_grad()
    def choose(self, observations, actions, queries):
        count = len(actions) * len(queries)
        support, results = zip(*observations, strict=True)
        points = np.repeat(np.array([support]), count, axis=0)
        outcomes = np.repeat(np.array([results]), count, axis=0)
        pairs = features(self.reader, points, outcomes, np.tile(queries, len(actions)),
                         np.repeat(actions, len(queries)), "cpu")
        scores = self(pairs).reshape(len(actions), len(queries)).mean(-1).tolist()
        threshold = max(scores) - 1e-6
        return min(action for action, score in zip(actions, scores, strict=True) if score >= threshold)


def draw_training():
    manifests, _labels, _, _, counts = trial.training_arrays()
    prior = trial.distribution([counts[index] + .5 for index in range(len(trial.FAMILIES))])
    batches = [[] for _ in range(4)]
    for episode in range(trial.TRAIN):
        _, rule, queries, candidates = trial.case("training", episode)
        offset = episode % len(batches)
        points = manifests[episode][:4 + offset]
        outcomes = tuple(rule.outcome(point) for point in points)
        queries, actions = queries[:4], candidates[3:]
        posterior = trial.allowed(prior, tuple(zip(points, outcomes, strict=True)))
        action_table, query_table = trial.TRUTH[:, actions], trial.TRUTH[:, queries]
        pa, pq = posterior @ action_table, posterior @ query_table
        joint = (action_table * posterior[:, None]).T @ query_table
        covariance = joint - pa[:, None] * pq[None, :]
        denominator = (pa * (1 - pa))[:, None]
        expected = np.divide(covariance ** 2, denominator, out=np.zeros_like(covariance), where=denominator > 1e-12)
        batches[offset].append((points, outcomes, actions, queries, expected.reshape(-1)))
    return batches


def fit(directory, baseline, release, device):
    directory.mkdir(parents=True, exist_ok=True)
    readers, metadata = load_reader(baseline)
    torch.manual_seed(SEED)
    reader = readers["connected"].to(device)
    planner = Planner(reader).to(device)
    sequences, targets = [], []
    for batch in draw_training():
        for begin in range(0, len(batch), 32):
            points, outcomes, actions, queries, target = zip(*batch[begin:begin + 32], strict=True)
            requested = np.concatenate([np.tile(query, len(action)) for query, action in zip(queries, actions, strict=True)])
            probes = np.concatenate([np.repeat(action, len(query)) for query, action in zip(queries, actions, strict=True)])
            repeats = len(actions[0]) * len(queries[0])
            sequences.append(features(reader, np.repeat(points, repeats, axis=0), np.repeat(outcomes, repeats, axis=0),
                                      requested, probes, device))
            targets.append(np.concatenate(target))
    representation = torch.cat(sequences)
    y = torch.tensor(np.concatenate(targets), dtype=torch.float32, device=device)
    rng = torch.Generator().manual_seed(SEED)
    opt = torch.optim.AdamW(planner.value.parameters(), lr=.003)
    trace = []
    for step in range(UPDATES):
        selected = torch.randint(len(y), (256,), generator=rng).to(device)
        error = torch.nn.functional.mse_loss(planner(representation[selected]), y[selected])
        opt.zero_grad(set_to_none=True)
        error.backward()
        opt.step()
        if step % 100 == 99:
            trace.append(float(error.detach()))
    artifact = save_model(planner.value, directory, "planner")
    log = {"run": RUN, "release": release, "updates": UPDATES, "seed": SEED, "examples": len(y),
           "trainableParameters": sum(value.numel() for value in planner.value.parameters()),
           "reader": metadata["models"]["connected"]["sha256"],
           "sha256": sha256(artifact.read_bytes()).hexdigest(), "lossEvery100": trace}
    (directory / "training.json").write_text(json.dumps(log, indent=2, sort_keys=True) + "\n")


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "evaluate", "stdio"):
        mode.add_argument(f"--{name}", action="store_true")
    mode.add_argument("--audit", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--release")
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(resolve, name="Learned prospective intervention", structured=True, payload_model=trial.Probe)
        return
    if args.train:
        fit(args.weights, args.baseline, args.release, args.device)
        return
    readers, metadata = load_reader(args.baseline)
    planner = Planner(readers["connected"]).eval()
    report = json.loads((args.weights / "training.json").read_text())
    path = args.weights / "planner.safetensors"
    assert report["reader"] == metadata["models"]["connected"]["sha256"]
    assert report["sha256"] == sha256(path.read_bytes()).hexdigest()
    planner.value.load_state_dict(load_file(path))
    metadata["planner"] = report
    if args.audit:
        with gzip.open(args.audit, "rt", encoding="utf-8") as stream:
            original = json.load(stream)
        result = trial.evaluate(readers, metadata, dict.fromkeys(("openapi", "mcp"), lambda req: resolve(**req)),
                                original["release"], connected=True, planner=planner)
        assert json.loads(json.dumps(result)) == original
        print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        return
    with (persistent_http_tool(publication=trial.API, provider=resolve, endpoint=trial.ROUTE) as http,
          grouped.mcp_tool(__file__, structured=True) as mcp):
        result = trial.evaluate(readers, metadata, {"openapi": http, "mcp": mcp}, args.release, connected=True,
                                planner=planner)
    with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as stream:
        stream.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())


if __name__ == "__main__":
    main()
