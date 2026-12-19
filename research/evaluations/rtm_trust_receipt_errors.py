"""R1502. Shared record-level delivery errors over frozen one-check decisions."""

import argparse
from itertools import combinations
from pathlib import Path

import numpy as np
import rtm_trust_receipt_verified as verified
import torch

trial = verified.trial
LOCK = "d2d88e6a8c2b3e00f687da9660727ddf7c0547c015852059ad32475e03b150a7"
PANELS = {"usual": slice(0, 8), "shifted": slice(8, 16)}


def inputs(path):
    with np.load(path, allow_pickle=False) as z:
        assert verified.fingerprint(z) == LOCK
        raw = dict(z)
    raw["policies"] = dict(
        zip(raw.pop("names").tolist(), raw.pop("actions"), strict=True)
    )
    return raw


def branches(raw, a):
    v = trial.plan.paths(raw["base"], raw["conditional"], a)
    p = verified.restore(v, raw["flags"], a)
    q = verified.restore(v, ~raw["flags"], a)
    return np.stack((p, q), 1)


def placement(n, k):
    rows = [ids for j in range(k + 1) for ids in combinations(range(n), j)]
    out = np.zeros((len(rows), n), bool)
    for i, ids in enumerate(rows):
        out[i, list(ids)] = True
    return out


def scatter(side, delta):
    assert side.shape == delta.shape and np.isin(side, [0, 1]).all()
    out = np.zeros((len(side), 2))
    out[np.arange(len(side)), side] = delta
    return out


def reductions(loss, side):
    assert loss.shape == (len(side), 2) and np.isfinite(loss).all()
    return loss[:, 0], scatter(side, loss[:, 1] - loss[:, 0])


def adverse(clean, change, budget):
    assert clean.ndim == 2 and change.shape == (*clean.shape, 2)
    assert isinstance(budget, int) and 0 <= budget <= 2
    n, m = clean.shape
    # Increasing candidate loss reduces its gain. Both arms share one bit per origin.
    harm = np.sort(np.maximum(0, change.reshape(n, -1)), axis=1)[:, ::-1]
    return clean.mean(1) - harm[:, :budget].sum(1) / m


def exhaustive(left, right, mask):
    # Evaluate both policies independently on each common placement, not on a difference vector.
    def check(arm):
        loss, side = arm
        n = len(loss) // 16
        rows = np.arange(16)[None, :] * 2 + side.reshape(n, 16)
        flipped = mask[:, rows]
        return np.where(
            flipped, loss[:, 1].reshape(n, 16), loss[:, 0].reshape(n, 16)
        ).mean(-1)

    return (check(right) - check(left)).min(0)


def by_domain(left, right, masks):
    a, c = reductions(*left)
    b, d = reductions(*right)
    clean = (b - a).reshape(-1, 16)
    harm = (c - d).reshape(-1, 16, 2)
    result = {"clean": clean.mean(1), "random": clean.mean(1) - harm.sum((1, 2)) / 256}
    for k in (1, 2):
        bound = adverse(clean, harm, k)
        np.testing.assert_allclose(
            bound, exhaustive(left, right, masks[k]), atol=1e-13, rtol=0
        )
        result[f"worst{k}"] = bound
    assert (result["worst2"] <= result["worst1"]).all()
    assert (result["worst1"] <= result["clean"] + 1e-14).all()
    return result


def describe(v, counts):
    assert v.shape == (16,)
    return {
        name: trial.trial.grade.compare(
            np.broadcast_to(v[s, None, None], (8, 16, 64)), counts
        )
        for name, s in PANELS.items()
    }


def evaluate(raw):
    counts = trial.trial.grade.draws()
    masks = {k: placement(32, k) for k in (1, 2)}
    y = raw["labels"]
    arms = {
        k: (((branches(raw, a) - y[:, None, :]) ** 2).mean(-1), a[:, 1])
        for k, a in raw["policies"].items()
    }
    baseline = ((raw["base"] - y) ** 2).mean(1)
    refs = {
        "none": (np.column_stack((baseline, baseline)), np.zeros(len(y), int)),
        "off": arms["off"],
    }
    result = {}
    for k, arm in arms.items():
        result[k] = {}
        for ref, other in refs.items():
            values = by_domain(arm, other, masks)
            result[k][ref] = {n: describe(v, counts) for n, v in values.items()}
    for v in result["off"]["off"].values():
        assert all(d["gain"] == 0 for d in v.values())
    return {
        "run": 1502,
        "basis": LOCK,
        "parent": verified.LOCK,
        "newTargets": 0,
        "patterns": {str(k): len(v) for k, v in masks.items()},
        "policies": result,
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    trial.b.decoder.print_report(evaluate(inputs(p.parse_args().basis)))
