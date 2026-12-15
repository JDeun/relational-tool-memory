"""Train or evaluate a connection-preserving neural reader of real execution evidence."""

import argparse
from functools import partial
import gzip
from hashlib import sha256
import json
from pathlib import Path
from shutil import copyfile
import sys
from time import monotonic

import numpy as np
from safetensors.torch import load_file
import torch
from torch.nn.functional import binary_cross_entropy_with_logits

from rtm_connected_memory import ConnectedMemory, encode
import rtm_grouped_memory_training as grouped
from rtm_matched_route_revalidation import persistent_http_tool
from rtm_multi_field_memory import MultiFieldMemory, save_model
import rtm_six_field_acquisition as trial

RUN = 574
METHODS = ("connected", "connectedIndividual")
resolve = partial(trial.provider, namespace=trial.CONNECTED_NAMESPACE)


def fit(directory, baseline, device, release):
    directory.mkdir(parents=True, exist_ok=True)
    inputs, known, choices, target, counts = trial.training_arrays()
    reference = json.loads((baseline / "training.json").read_text())
    baseline_path = baseline / "relation.safetensors"
    entry = reference["models"]["relation"]
    assert related_file_hash(baseline_path) == entry["sha256"]
    copyfile(baseline_path, directory / baseline_path.name)
    x, y, q = map(np.array, (inputs, known, choices))
    batches = [encode(x[:, :size], y[:, :size], q).to(device) for size in range(4, 8)]
    labels = torch.tensor(target, dtype=torch.float32, device=device)
    metadata = {"run": RUN, "release": release, "updates": trial.UPDATES, "seed": trial.SEED,
                "examples": trial.TRAIN, "familyCounts": [counts[k] for k in range(len(trial.FAMILIES))],
                "models": {"relation": entry}}
    for method in METHODS:
        torch.manual_seed(trial.SEED)
        rng = torch.Generator().manual_seed(trial.SEED)
        model = ConnectedMemory(method == "connected").to(device)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        trace = []
        for update in range(trial.UPDATES):
            selected = torch.randint(trial.TRAIN, (32,), generator=rng).to(device)
            loss = binary_cross_entropy_with_logits(model.read_encoded(batches[update % 4][selected]), labels[selected])
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if update % 100 == 99:
                trace.append(float(loss.detach()))
        artifact = save_model(model, directory, method)
        metadata["models"][method] = {"parameters": sum(value.numel() for value in model.parameters()),
                                      "sha256": related_file_hash(artifact), "lossEvery100": trace}
    assert metadata["models"]["connected"]["parameters"] == metadata["models"]["connectedIndividual"]["parameters"]
    (directory / "training.json").write_text(json.dumps(metadata, indent=2, sort_keys=True) + "\n")


def related_file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def load(directory):
    metadata = json.loads((directory / "training.json").read_text())
    models = {}
    for name, entry in metadata["models"].items():
        path = directory / f"{name}.safetensors"
        assert related_file_hash(path) == entry["sha256"]
        model = (MultiFieldMemory(True) if name == "relation" else ConnectedMemory(name == "connected")).eval()
        model.load_state_dict(load_file(path))
        models[name] = model
    return models, metadata


def main():
    parser = argparse.ArgumentParser()
    modes = parser.add_mutually_exclusive_group(required=True)
    for name in ("train", "evaluate", "stdio"):
        modes.add_argument(f"--{name}", action="store_true")
    modes.add_argument("--audit", type=Path)
    parser.add_argument("--weights", type=Path)
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--release")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--timing", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    if args.stdio:
        grouped.stdio(resolve, name="Connected six field validation", structured=True, payload_model=trial.Probe)
        return
    started = monotonic()
    if args.train:
        fit(args.weights, args.baseline, args.device, args.release)
    else:
        models, metadata = load(args.weights)
        if args.audit:
            with gzip.open(args.audit, "rt", encoding="utf-8") as handle:
                original = json.load(handle)
            calls = dict.fromkeys(("openapi", "mcp"), lambda req: resolve(**req))
            result = trial.evaluate(models, metadata, calls, original["release"], connected=True)
            assert json.loads(json.dumps(result)) == original
            print(json.dumps({"policies": len(result["rows"]), "forecastSeal": result["forecastSeal"]}, sort_keys=True))
        else:
            with (persistent_http_tool(publication=trial.API, provider=resolve, endpoint=trial.ROUTE) as http,
                  grouped.mcp_tool(__file__, structured=True) as mcp):
                result = trial.evaluate(models, metadata, {"openapi": http, "mcp": mcp}, args.release, connected=True)
            with gzip.GzipFile(fileobj=sys.stdout.buffer, mode="wb", mtime=0) as handle:
                handle.write(json.dumps(result, sort_keys=True, separators=(",", ":")).encode())
    if args.timing:
        args.timing.write_text(json.dumps({"seconds": round(monotonic() - started, 3),
                                           "phase": "train" if args.train else "audit" if args.audit else "evaluate"},
                                          sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
