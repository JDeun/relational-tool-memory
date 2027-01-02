"""R810. Sealed first-request memory for selecting which record to verify."""

import argparse
from pathlib import Path

import numpy as np
import rtm_notice_verification as check
import torch

direction = check.direction
b, ROOT = direction.b, direction.ROOT
runs = (direction.policy.run, direction.test)
INDEX = np.r_[0:32, 512:544]


def joint(a, c, r, h, match):
    # h is P(a matching claim | original history, past evidence).
    high = np.clip((h - 0.15) / 0.7, 0, 1)
    mass = []
    for claim in (False, True):
        for rate, prob in ((0.15, 1 - high), (0.85, high)):
            for original, prior, pred in ((False, 1 - r, c), (True, r, a)):
                likelihood = rate if claim == original else 1 - rate
                weight = (match == claim) * prob * prior * likelihood
                mass.extend([weight * (1 - pred), weight * pred])
    x = np.stack(mass, axis=-1)
    x /= x.sum(-1, keepdims=True)
    assert np.isfinite(x).all() and x.min() >= 0
    return x


def examples(run, x):
    order, swap, u, _, rates = run.assignments()
    order, swap, u = (v[INDEX] for v in (order, swap, u))
    truth = np.broadcast_to(rates["mixed"], (1024, 8, 4))[INDEX]
    match = (u < truth) ^ swap
    panel = x[order, swap.astype(int)]
    a, c, _, r = np.moveaxis(panel[..., 0, :], -1, 0)
    final = panel[..., -1, 3]
    odds = np.ones((len(order), 4))
    starts = []
    for j in range(8):
        starts.append((0.15 + 0.85 * odds) / (1 + odds))
        agreement = np.where(match[:, j], final[:, j], 1 - final[:, j])
        factor = 0.15 + 0.7 * agreement
        odds *= factor / (1 - factor)
    h = np.stack(starts, axis=1)
    return joint(a, c, r, h, match)


def rows(arrays):
    x = np.stack(arrays)
    assert x.shape == (2, 64, 8, 4, 16)
    return [[0, row, 0.5] for row in x.reshape(-1, 16).tolist()]


def sealed_inputs():
    arrays = []
    for version, run in zip((803, 806), runs, strict=True):
        file = ROOT / f"rtm-autoresearch-{version}-notice-evidence.json.gz"
        arc = b.fresh.read(file)
        assert arc["seal"] == run.digest(arc["sealed"])
        arrays.append(examples(run, np.asarray(arc["sealed"]["data"]["traces"])))
    return rows(arrays)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    inputs = sealed_inputs()
    b.fresh.write(args.output, {"rows": inputs})
    print(len(inputs), runs[0].digest(inputs))
