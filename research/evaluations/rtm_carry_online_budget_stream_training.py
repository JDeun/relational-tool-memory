"""R5369–5372. Reweight archived training paths by pre-request disagreement."""

import argparse
from pathlib import Path
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_stream_request as request
import torch

REG = "422838b55024a381fa931ffbc111f48d7bcfe0c9"
ROOT = request.ROOT
pred = request.evidence.history.value.pred
matching = request.gate.direct.matching
SCORES = (
    "72b7ad79b1a2f67d9ac6439da52143f0597a77803d95a833f77939b4852e7b5b",
    "6ff74e4c6927622a795b2f7959b06e7adbad614f12dca142670af2909c371337",
    "b0bdd7e5b582326a514f4b5e99815acbb070c15bc977f79ac599cafcba240593",
    "5c670c3aeabd122fa3975646fd1c1e5ad525783e7146fec15900e72e7972ccd9",
)


def path(i, folder=ROOT):
    if i not in range(4):
        raise ValueError("Invalid training batch")
    return folder / f"rtm-autoresearch-{5369 + i}-stream-training.npz"


def enumerate_pairs(score):
    if score.shape != (32, 9) or not np.isfinite(score).all():
        raise ValueError("Expected 32 histories with nine paths")
    i, j = np.triu_indices(32, 1)
    joint = np.outer(matching.W, matching.W)
    diff = score[i, :, None] - score[j, None, :]
    left = (diff > 0) + 0.5 * (diff == 0)
    out = np.zeros_like(score, dtype=float)
    np.add.at(out, i, (left * joint).sum(2))
    np.add.at(out, j, ((1 - left) * joint).sum(1))
    out /= 31
    err = float(abs(out - matching.allocation(score).sum(1) / 31).max())
    assert err < 1e-12 and abs(out.sum() - 16) < 1e-12
    return out, left, err


def allocation(original, disagreement):
    w, a, ea = enumerate_pairs(original)
    v, b, eb = enumerate_pairs(disagreement)
    delta = float((abs(a - b) * np.outer(matching.W, matching.W)).sum((1, 2)).mean())
    return np.stack([w, v]), delta, max(ea, eb)


def compute(i):
    assert pred.sha(pred.output(i)) == SCORES[i]
    with np.load(pred.inputs.path(i)) as d, np.load(pred.output(i)) as z:
        source = pred.sha(pred.inputs.path(i))
        assert str(z["input"]) == source
        steps, flips = d["steps"], d["flips"]
        first, stop, original = z["first"], z["stop"], z["grid"][..., 5, 0]
    assert (
        steps[np.arange(256)[None, :, None], stop] + 2 <= steps[None, :, 5, None]
    ).all()
    src = pred.inputs.panels.panel(i)
    rows = []
    equal = 0
    with patch.object(request.factor.panel.ref, "panel", src):
        for h, (args, slots, bits) in enumerate(request.factor.panel.ref.rows()):
            packed, n = request.row(args, slots, bits, steps[h], flips[h], first[:, h])
            rows.append(packed[0])
            equal += n
            if h == 0 or (h + 1) % 64 == 0:
                print(5369 + i, h + 1, flush=True)
    probabilities = np.stack(rows, axis=2)
    assert probabilities.shape == (2, 2, 256, 9) and equal > 0
    err = float(abs(probabilities[0] - original).max())
    assert err < 1e-10, err
    disagreement = abs(probabilities[0] - probabilities[1])
    weights = np.zeros((2, 2, 256, 9))
    changes = np.zeros((2, 8))
    diff = 0.0
    for t in range(2):
        for j in range(8):
            sl = slice(j * 32, j * 32 + 32)
            w, c, e = allocation(original[t, sl], disagreement[t, sl])
            weights[:, t, sl] = w
            changes[t, j] = c
            diff = max(diff, e)
    return {
        "run": 5369 + i,
        "registration": REG,
        "scores": SCORES[i],
        "source": source,
        "probabilities": probabilities,
        "methods": ["long", "disagreement"],
        "weights": weights,
        "changes": changes,
        "duplicates": equal,
        "errors": [err, diff],
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    parser = argparse.ArgumentParser(allow_abbrev=False)
    parser.add_argument("runs", type=int, nargs="+", choices=range(5369, 5373))
    parser.add_argument("--folder", type=Path, default=ROOT)
    args = parser.parse_args()
    torch.set_num_threads(1)
    for run in args.runs:
        dest = path(run - 5369, args.folder)
        if dest.exists():
            raise FileExistsError(dest)
        record = compute(run - 5369)
        with dest.open("xb") as out:
            np.savez_compressed(out, **record)
        print(run, record["errors"], pred.sha(dest), flush=True)
