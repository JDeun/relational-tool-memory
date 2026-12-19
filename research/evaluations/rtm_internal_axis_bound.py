"""R980. Bound all two-axis attenuations relative to the normal cause."""

import argparse
import heapq
from itertools import product
from pathlib import Path

import numpy as np
import rtm_internal_scale_bound as scale
import torch

internal, direct, b = scale.internal, scale.direct, scale.b


def bound(joint, score, y, limit=20000):
    assert limit >= 4
    joint = joint.reshape(-1, 3, 2)
    s = score.reshape(-1, 3)
    y = y.ravel()
    d = s[:, 1:] - s[:, :1]
    assert np.isfinite(d).all()
    curvature = 5 * np.mean(d**2, axis=0) / 64
    baseline = float(((joint[:, :, 1].sum(-1) - y) ** 2).mean())
    cache = {}
    boxes = []
    best = 0.0
    point = (0.0, 0.0)

    def push(lo, hi):
        nonlocal best, point
        maximum = -np.inf
        for z in product(*zip(lo, hi, strict=True)):
            if z not in cache:
                scores = np.zeros_like(s)
                scores[:, 1:] = d * z
                prediction = direct.forecast(joint, scores)
                cache[z] = baseline - float(((prediction - y) ** 2).mean())
            maximum = max(maximum, cache[z])
            if cache[z] > best:
                best, point = cache[z], z
        errors = curvature * np.square(np.subtract(hi, lo))
        upper = float(maximum + errors.sum() + 1e-12)
        heapq.heappush(boxes, (-upper, lo, hi, int(errors.argmax())))

    push((0.0, 0.0), (1.0, 1.0))
    while (
        -boxes[0][0] >= 0.0005
        and best < 0.0005
        and -boxes[0][0] - best > 1e-6
        and len(cache) + 2 <= limit
    ):
        _, lo, hi, axis = heapq.heappop(boxes)
        midpoint = (lo[axis] + hi[axis]) / 2
        left, right = list(hi), list(lo)
        left[axis] = right[axis] = midpoint
        push(lo, tuple(left))
        push(tuple(right), hi)
    upper = -boxes[0][0]
    assert len(cache) <= limit and best <= upper + 1e-12
    assert abs(cache[0.0, 0.0]) < 1e-12
    assert (
        abs(
            cache[1.0, 1.0]
            - (baseline - float(((direct.forecast(joint, s) - y) ** 2).mean()))
        )
        < 1e-12
    )
    return {
        "evaluated": len(cache),
        "attained": best,
        "location": list(point),
        "upper": upper,
        "original": cache[1.0, 1.0],
        "result": "below"
        if upper < 0.0005
        else "reached"
        if best >= 0.0005
        else "inconclusive",
    }


def report(folder, model):
    cert = scale.report(folder, model)
    path = folder / f"r912-{model}.json.gz"
    proof = b.fresh.read(path)
    assert b.decoder.sha256_file(path) == cert["proof"]
    ref = internal.full.ROOT / f"rtm-autoresearch-903-{model}.json.gz"
    s, ok, preserved = internal.validate(proof, model, b.fresh.read(ref)["report"])
    assert ok and preserved
    _, joint, _, y, _, _ = direct.load()
    panels = {}
    for i, k in enumerate(direct.phases.IDS):
        row = bound(joint[i], s[i], y[i])
        old = cert["panels"][k]
        assert abs(row["original"] - old["originalGain"]) < 1e-12
        assert row["upper"] + 1e-12 >= old["attenuate"]["best"]
        panels[k] = row
    return cert, {
        "run": 980,
        "model": model,
        "newTargets": 0,
        "proof": cert["proof"],
        "panels": panels,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--model", choices=internal.full.score.MODELS, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    one, two = report(args.folder, args.model)
    b.decoder.print_report({"one": one, "two": two})
