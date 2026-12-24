"""Pre-score recording of fresh SQLite evidence and selective answer decisions."""

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_paircheck import EXPECTED, _validate

REG = "9fe46512777cb7f32566fab35915f61a58953754"
PAIR = "9ae16485e0637f2604d5c62ddceacd9557e81ae6d4164fcabed71c5aad952764"
RULES = ("random", "trust", "margin", "shuffled", "weighted")
ARMS = tuple(EXPECTED["arms"])


def capture(folder):
    import rtm_repair_memodaycopyplan_data as plan
    import rtm_repair_memodayscalelog_data as route
    from rtm_prefix_locks import PINS
    from rtm_repair_memodaycopyplan_measure import inputs, measure, policies

    bank = inputs(route.read(9329)["route"], 976401)
    obs = measure(bank, *policies(plan.read(9668)), seed=976403)
    for key in ("site", "copy", "reply", "prob"):
        z = obs[key]
        np.testing.assert_array_equal(z[..., :2, :, :], z[..., 2:, :, :])
    io.save(
        folder / "measure.json",
        {
            "registration": REG,
            "sources": [PINS[9329], PINS[9668]],
            "sqlite": sqlite3.sqlite_version,
            "seeds": [976401, 976402, 976403],
            "layout": "Fresh R9750-format histories for 24 of 32 selective answers. Use first policy.",
        },
        {**bank, **obs},
    )


def _read(path, sha):
    if io.sha(path) != sha:
        raise ValueError("Unregistered evidence")
    data = path.with_suffix(".npz")
    info = json.loads(path.read_text())
    if info["registration"] != REG or io.sha(data) != info["raw"]:
        raise ValueError("Modified measurements")
    # Only the prior and observed posterior enter the pre-score stage.
    with np.load(data, allow_pickle=False) as bank:
        return bank["old"], bank["prob"][..., 0, :]


def _orders(seed, n):
    rng = np.random.default_rng(seed)
    return np.stack([rng.permutation(32) for _ in range(n)])[
        :, None, None, None, None, :
    ]


def _select(value, priority):
    value, priority = np.broadcast_arrays(value, priority)
    ordered = np.take_along_axis(value, priority, -1)
    # The eighth ordered score is the last deferred one. Break ties in order
    # of increasing preassigned priority without perturbing any logit.
    pos = np.argsort(ordered, axis=-1, kind="stable")[..., :8]
    excluded = np.take_along_axis(priority, pos, -1)
    keep = np.ones(value.shape, bool)
    np.put_along_axis(keep, excluded, False, axis=-1)
    return keep


def project(scores, old, prob):
    n = len(old)
    if (
        not n
        or old.dtype != np.int8
        or old.shape != (n, 32)
        or not np.isin(old, [-1, 1]).all()
    ):
        raise ValueError("Need 32 historical directions")
    if (
        scores.shape != (7, 8, 4, 2)
        or scores.dtype != np.float32
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need finite FP32 Dory margins")
    if (
        prob.shape != (n, 3, 2, 4, 32)
        or prob.dtype != np.float64
        or not ((0 <= prob) & (prob <= 1)).all()
    ):
        raise ValueError("Invalid posterior")
    if not np.array_equal(prob[..., :2, :], prob[..., 2:, :]):
        raise ValueError("Posterior did not restore")
    index = np.random.default_rng(976404).permutation(32)
    p = prob[..., None, :]
    side = (
        (old[:, None, None, None, None, :] < 0)
        ^ np.array([False, True])[:, None]
        ^ (p > 0.5)
    )
    q = np.maximum(p, 1 - p)
    placebo = np.take_along_axis(q, _orders(976406, n), -1)
    rank = _orders(976405, n)
    priority = rank.argsort(axis=-1)
    pred = np.empty((7, *side.shape), bool)
    keep = np.empty((5, *pred.shape), bool)
    keep[0] = rank >= 8
    keep[1] = _select(q, priority)
    for i, pair in enumerate(scores.reshape(7, 32, 2)[:, index].astype(np.float64)):
        a, b = pair.T
        u = np.where(side, b, a)
        v = np.where(side, a, b)
        pred[i] = u > 0
        sign = np.where(pred[i], 1.0, -1.0)
        keep[2, i] = _select(abs(u), priority)
        for rule, w in ((3, placebo), (4, q)):
            keep[rule, i] = _select(sign * (w * u + (1 - w) * v), priority)
    if not (keep.sum(-1) == 24).all():
        raise ValueError("Coverage changed")
    for x in (pred, keep):
        np.testing.assert_array_equal(x[..., :2, :, :], x[..., 2:, :, :])
    return {"index": index, "pred": pred, "keep": keep}


def freeze(folder, digest, prior):
    path = prior / "pair.json"
    data = io.load(path, PAIR)
    meta = json.loads(path.read_text())
    if any(meta.get(k) != v for k, v in EXPECTED.items()):
        raise ValueError("Wrong margins")
    _validate(data)
    old, p = _read(folder / "measure.json", digest)
    if len(old) != 512:
        raise ValueError("Expected 512 history pairs")
    choices = project(data["scores"], old, p)
    io.save(
        folder / "seal.json",
        {
            "registration": REG,
            "sources": [digest, PAIR],
            "seeds": [976404, 976405, 976406],
            "arms": ARMS,
            "rules": RULES,
            "layout": "keep axes rule, arm, history, copy, twin, phase, orientation, site. pred fixed across rules. index maps sites to frozen Dory pairs.",
        },
        choices,
    )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    steps = ap.add_subparsers(dest="command", required=True)
    steps.add_parser("capture").add_argument("folder", type=Path)
    frozen = steps.add_parser("freeze")
    frozen.add_argument("folder", type=Path)
    frozen.add_argument("digest")
    frozen.add_argument("prior", type=Path)
    args = ap.parse_args()
    if args.command == "capture":
        capture(args.folder)
    else:
        freeze(args.folder, args.digest, args.prior)
