"""R2179. Search every attainable threshold using training rewards alone."""

import json
import sys

import numpy as np
import rtm_carry_online_current_anchor_fit as anchor
import torch

WEIGHT = anchor.select.WEIGHT
SKIP = 2.0


def choose(values, cuts):
    hits = values >= np.array(cuts)[:, None, None, None]
    return np.where(hits.any(-1), hits.argmax(-1), -1)


def grid(x, reward):
    n = len(x)
    assert x.shape == reward.shape == (n, 9, 8)
    assert np.isfinite(reward).all() and 0 <= x.min() <= x.max() < SKIP
    cuts = np.unique(np.r_[x.ravel(), SKIP])
    available = np.zeros((n, len(cuts)), bool)
    available[np.arange(n)[:, None], np.searchsorted(cuts, x.reshape(n, -1))] = True
    available[:, -1] = True
    calls, gains = np.empty((2, len(cuts), n))
    for lo in range(0, len(cuts), 64):
        sl = slice(lo, lo + 64)
        idx = choose(x, cuts[sl])
        selected = np.take_along_axis(reward[None], idx[..., None], axis=-1)[..., 0]
        calls[sl] = (idx >= 0) @ WEIGHT
        gains[sl] = np.where(idx >= 0, selected, 0.0) @ WEIGHT
    assert np.all(np.diff(calls, axis=0) <= 0)
    return cuts, available, calls, gains


def best(cuts, available, calls, gains, keep):
    # Omit both validation utilities and threshold values seen only in validation.
    candidates = np.flatnonzero(available[keep].any(0))
    u = gains[:, keep].sum(1)[candidates]
    c = calls[:, keep].sum(1)[candidates]
    return int(candidates[np.lexsort((-cuts[candidates], c, -u))[0]])


def report(lock):
    x, _, reward, cut = anchor.load(lock)
    values = x.numpy()[..., 0, 5]
    table = grid(values, reward.numpy())
    cuts, _, calls, gains = table
    rows = np.arange(len(x))
    j = best(*table, rows)
    held = np.array([best(*table, rows[rows != i]) for i in rows])
    assert cuts[-1] == SKIP and not calls[-1].any() and not gains[-1].any()
    return {
        "run": 2179,
        "source": lock,
        "thresholds": len(cuts),
        "threshold": float(cuts[j]),
        "referenceCut": cut,
        "trainingCall": float(calls[j].mean()),
        "trainingReward": float(gains[j].mean()),
        "heldCuts": cuts[held].tolist(),
        "heldCalls": calls[held, rows].tolist(),
        "heldRewards": gains[held, rows].tolist(),
        "heldCall": float(calls[held, rows].mean()),
        "heldReward": float(gains[held, rows].mean()),
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
