"""R839. Differentiate a reversible history update inside a frozen causal LM."""

import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import rtm_relation_subspace as projection
import torch

fresh, hidden, cross = projection.fresh, projection.hidden, projection.cross


def prepare():
    root = Path("research/results")
    report = json.loads((root / "rtm-autoresearch-834-update.json").read_bytes())
    rows = fresh.read(root / "rtm-autoresearch-834-inputs.json.gz")["rows"]
    assert projection.digest(rows) == report["inputs"]
    old = json.loads((root / "rtm-autoresearch-814-pair.json").read_bytes())
    path = root / "rtm-autoresearch-814-paths.json.gz"
    assert old["sha256"] == hidden.sha256_file(path)
    data = fresh.read(path)["803"]
    idx = np.arange(32)
    x = np.array([r[1] for r in rows]).reshape(8, 32, 4, 2, 2, 16)[0, idx, idx % 4, (idx // 4) % 2]
    return {
        "source": data["seal"],
        "rows": [[0, row, 0.5] for row in x[:, 1].tolist()],
        "labels": [v[0] for v in data["labels"]],
    }


def write(memory, delta, matrix, active):
    block = memory[:, 16:24]
    change = delta if active else torch.zeros_like(delta)
    new = (memory[:, 24:32] if active else block) + change @ matrix
    return torch.cat([memory[:, :24], new, memory[:, 32:]], -1)


def probe(args):
    data = fresh.read(args.data)
    runtime, bridge = hidden.load_runtime(args)
    with torch.no_grad():
        bridge.projection[:, 16:32].copy_(projection.reshape(bridge.projection[:, 16:32]))
    batch, memory, _ = cross.tensors(runtime, data["rows"])
    y = torch.tensor(data["labels"], device=runtime.device, dtype=torch.float32)
    assert y.shape == (32,)
    delta = memory[:, 24:32] - memory[:, 16:24]
    matrix = torch.zeros(8, 8, device=runtime.device, requires_grad=True)

    def predict(active):
        return runtime.odds(batch, bridge, write(memory, delta, matrix, active))

    def loss(logits):
        return (logits.sigmoid() - y).square().mean()

    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        prior = predict(False)
        frozen = runtime.odds(batch, bridge, memory)
    torch.cuda.synchronize()
    start = perf_counter()
    current = predict(True)
    before = loss(current)
    before.backward()
    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    peak = torch.cuda.max_memory_allocated()
    grad = matrix.grad.detach().clone()
    norm = float(grad.norm())
    clean = all(p.grad is None and not p.requires_grad for m in (runtime.model, bridge) for p in m.parameters())
    finite = bool(torch.isfinite(grad).all()) and norm > 0
    with torch.no_grad():
        if finite:
            matrix.sub_(grad * (0.05 / norm))
        updated = predict(True)
        removed = predict(False)
        restored = predict(True)

    def diff(a, c):
        return float((a.detach() - c.detach()).abs().max())

    errors = {"initial": diff(current, frozen), "withdraw": diff(prior, removed), "restore": diff(updated, restored)}
    passed = finite and clean and max(errors.values()) <= 1e-6 and diff(updated, current) > 0
    result = {
        "run": 839,
        "model": args.model,
        "inputs": projection.digest(data),
        "bridge": hidden.sha256_file(args.bridge),
        "layer": runtime.layer_path,
        "frozen": clean,
        "norm": norm,
        "gradient": grad.cpu().tolist(),
        "matrix": matrix.detach().cpu().tolist(),
        "errors": errors,
        "stepLogitChange": diff(updated, current),
        "before": float(before.detach()),
        "after": float(loss(updated)),
        "seconds": elapsed,
        "peakBytes": peak,
        "pass": passed,
        "logits": {
            k: v.detach().cpu().tolist()
            for k, v in (
                ("prior", prior),
                ("frozen", frozen),
                ("initial", current),
                ("updated", updated),
                ("withdrawn", removed),
                ("restored", restored),
            )
        },
    }
    fresh.write(args.output, result)
    print({k: v for k, v in result.items() if k not in ("logits", "matrix", "gradient")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("prepare", "probe"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model", choices=("olmo-1b", "qwen-2b"))
    for k in ("checkpoint", "bridge", "report", "data", "output"):
        parser.add_argument("--" + k, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.mode == "prepare":
        fresh.write(args.output, prepare())
    else:
        probe(args)
