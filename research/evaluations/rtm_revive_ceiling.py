"""Evaluator-only conditional expectations, using integer mass at every decision."""

import json
import sys
from pathlib import Path

import numpy as np
import rtm_revive_cell as cell
import rtm_revive_direct as direct
import rtm_revive_trial as trial
from rtm_revive_policy import plan
from rtm_revive_stream import generate

# 100 probability tickets, 16 common masks, 15 possible local replacements,
# 65536 independent four-endpoint assignments.
DEN = 100 * 16 * 15 * 65536
WEIGHT = [
    [60, 4, 3, 3, 4, 3, 3, 20],
    [8, 32, 20, 10, 4, 3, 3, 20],
    [5, 2, 2, 1, 30, 25, 15, 20],
]
NAMES = ("inside", "removed", "late", "pooled", "whole", "logistic")


def schedule(repeat):
    # Reproduce the frozen draw order with a second, per-row transition loop.
    rng = np.random.default_rng(509102001 + repeat)
    changed = np.zeros((96, 16), bool)
    for i in range(1, 96, 2):
        changed[i, rng.choice(16, 4, replace=False)] = True
    x = rng.integers(16, size=(96, 20, 4))
    modes = np.empty((96, 16), int)
    edit = np.full((96, 16), -1, int)
    regimes = rng.integers(3, size=96)
    for t in range(16):
        if t > 0:
            sel = rng.random(96) < 0.15
            regimes[sel] = (regimes[sel] + rng.integers(1, 3, 96)[sel]) % 3
        modes[:, t] = regimes
        tickets = rng.integers(100, size=96)
        mask = rng.integers(16, size=96)
        for i in range(96):
            k = np.searchsorted(np.cumsum(WEIGHT[regimes[i]]), tickets[i], side="right")
            pos = t + 4
            if k < 4:
                x[i, pos] = x[i, pos - 1 - k]
            elif k < 7:
                v = x[i, pos - 1]
                x[i, pos] = v ^ ((x[i, pos + 2 - k] ^ v) & mask[i])
        ids = np.flatnonzero(changed[:, t])
        edit[ids, t] = rng.integers(4, size=len(ids))
        delta = rng.integers(1, 16, len(ids))
        for i, d in zip(ids, delta, strict=True):
            j = edit[i, t]
            x[i, pos, j] = (x[i, pos, j] + d) % 16
    expected, shifts = generate(repeat, True)
    if not np.array_equal(expected, x) or not np.array_equal(shifts, changed):
        raise RuntimeError("different schedule")
    return x, modes.ravel(), edit.ravel()


def mass(h, weights, edit):
    """The observation at a target has the same value as the edited coordinate."""
    if (
        len(weights) != 8
        or sum(weights) != 100
        or min(weights) < 0
        or edit not in (-1, 0, 1, 2, 3)
    ):
        raise ValueError("invalid regime")
    y = np.zeros((4, 16, 256), dtype=np.int64)
    pairs = np.arange(256)
    amount = weights[7] * (DEN // 100)
    y[0, pairs // 16, pairs] = amount // 256
    y[1, pairs % 16, pairs] = amount // 256
    y[2:] = amount // 4096

    def add(frame, units):
        v = list(frame)
        for d in range(1, 16) if edit >= 0 else [0]:
            if edit >= 0:
                v[edit] = (frame[edit] + d) % 16
            joint = v[0] * 16 + v[1]
            for j, o in enumerate(v):
                y[j, o, joint] += units

    unit = 65536 * (15 if edit < 0 else 1)
    for lag in range(1, 5):
        add(h[-lag], weights[lag - 1] * 16 * unit)
    for lag in range(2, 5):
        for m in range(16):
            w = [
                (old & m) | (now & (15 ^ m))
                for old, now in zip(h[-lag], h[-1], strict=True)
            ]
            add(w, weights[lag + 2] * unit)
    if not (y.sum((1, 2)) == DEN).all() or not (y.sum(1) == y.sum(1)[:1]).all():
        raise ArithmeticError("mass imbalance")
    return y


def fixed(raw, j, x):
    state, w, log = trial.train(j)
    if log["hash"] != raw["fitted"]["hash"]:
        raise ValueError("coefficient mismatch")
    h = np.stack([x[:, t : t + 16] for t in range(4)], 2).reshape(-1, 4, 4)
    y = x[:, 4:].reshape(-1, 4)
    p = direct.infer(state, h)
    for k in cell.MODES:
        p[k] = cell.read(w[k], h, k)[0]
    actions = {}
    for k in NAMES:
        _, a, lookup, _ = plan(h, trial.mix(p[k]))
        idx = np.arange(len(a))
        used = lookup[idx, a]
        actual = used[idx, y[idx, a]]
        if a.tolist() != raw["actions"][k] or actual.tolist() != raw["pred"][k]:
            raise ValueError("fixed policy changed")
        actions[k] = (a, used)
    return h.tolist(), actions


def evaluate(raw, j):
    x, regime, edit = schedule(j)
    h, paths = fixed(raw, j, x)
    totals = {k: [0, 0, 0] for k in paths}
    upper = 0
    for i, row in enumerate(h):
        distribution = mass(row, WEIGHT[regime[i]], int(edit[i]))
        utilities = distribution.max(axis=2).sum(axis=1)
        best = int(max(utilities))
        upper += best
        for k, (actions, decoder) in paths.items():
            a = actions[i]
            utility = int(utilities[a])
            success = int(distribution[a, np.arange(16), decoder[i]].sum())
            tot = totals[k]
            tot[0] += success
            tot[1] += best - utility
            tot[2] += utility - success
    assert all(min(v) >= 0 and sum(v) == upper for v in totals.values())
    assert 16 * upper <= 13 * DEN * len(h)
    policies = {}
    for k, vals in totals.items():
        policies[k] = dict(zip(("both", "action_gap", "decode_gap"), vals, strict=True))
    return {"units": DEN, "n": len(h), "upper": upper, "policies": policies}


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise ValueError("need two trials")
    print(
        json.dumps(
            [
                evaluate(json.loads(Path(path).read_bytes()), j)
                for j, path in enumerate(sys.argv[1:])
            ],
            indent=2,
            sort_keys=True,
        )
    )
