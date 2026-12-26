"""R979. Numerical upper bound for any scalar on a frozen internal cause update."""

import argparse
import json
import math
from pathlib import Path

import numpy as np
import rtm_cause_mixture_internal as internal
import torch

direct, b = internal.direct, internal.b


def bound(joint, score, y):
    assert np.isfinite(score).all() and np.isin(y, [0, 1]).all()
    assert joint.shape == (*y.shape, 3, 2) and score.shape == (*y.shape, 3)
    joint = joint.reshape(-1, 3, 2)
    y = y.ravel()
    s = score.reshape(-1, 3)
    mass = joint.sum(-1)
    positive = joint[..., 1]
    curvature = float(0.625 * np.mean(np.ptp(s, axis=1) ** 2))
    n = max(1, math.ceil(math.sqrt(curvature / 8e-7)))
    slack = curvature / (8 * n * n)
    assert slack <= 1e-7

    def loss(alpha):
        logits = alpha * s
        weights = np.exp(logits - logits.max(-1, keepdims=True))
        p = (weights * positive).sum(-1) / (weights * mass).sum(-1)
        return float(np.mean((y - p) ** 2))

    baseline = loss(0.0)
    actual = baseline - loss(1.0)
    regions = {}
    for label, sign in (("attenuate", 1), ("reverse", -1)):
        grid = sign * np.linspace(0.0, 1.0, n + 1)
        gains = np.array([baseline - loss(x) for x in grid])
        j = int(np.argmax(gains))
        upper = float(gains[j] + slack + 1e-12)
        regions[label] = {
            "best": float(gains[j]),
            "alpha": float(grid[j]),
            "upper": upper,
            "belowMargin": upper < 0.0005,
        }
    return {
        "segmentsPerSide": n,
        "curvature": curvature,
        "interpolation": slack,
        "removedBrier": baseline,
        "originalGain": actual,
        **regions,
    }


def report(folder, model):
    path = folder / f"r912-{model}.json.gz"
    source = json.loads((folder / f"{model}.json").read_bytes())
    assert b.decoder.sha256_file(path) == source["sha256"]
    original = internal.full.ROOT / f"rtm-autoresearch-903-{model}.json.gz"
    s, ok, preserved = internal.validate(
        b.fresh.read(path), model, b.fresh.read(original)["report"]
    )
    assert ok and preserved and source["valid"] and source["ordinary"]
    _, joint, _, y, _, _ = direct.load()
    rows = {}
    for i, k in enumerate(direct.phases.IDS):
        item = bound(joint[i], s[i], y[i])
        row = source["panels"][str(k)]
        assert abs(item["originalGain"] - row["gain"]) < 1e-12
        assert abs(item["removedBrier"] - row["brier"] - row["gain"]) < 1e-12
        rows[k] = item
    return {
        "run": 979,
        "model": model,
        "newTargets": 0,
        "proof": source["sha256"],
        "panels": rows,
        "closeAttenuation": any(d["attenuate"]["belowMargin"] for d in rows.values()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--model", choices=internal.full.score.MODELS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    b.decoder.print_report(report(args.folder, args.model))
