"""R1504. Recondition one delivered provenance bit on each observation prefix."""

import argparse
import json
from pathlib import Path

import numpy as np
import rtm_trust_receipt_errors as err
import torch

source, trial = err.verified, err.trial
PRIMARY = "adaptive"
MODES = {
    "full": 0.0,
    "low": 1 / 64,
    PRIMARY: 1 / 16,
    "eighth": 1 / 8,
    "quarter": 1 / 4,
    "neutral": 1 / 2,
    "once": 1 / 16,
    "binary": 1 / 16,
}


def weight(r, e):
    assert 0 <= e <= 0.5 and np.isfinite(r).all() and r.min() > 0 and r.max() <= 1
    num = (1 - 2 * e) * r
    return num / (e + num)


def evidence(mass, actions, flags):
    n, h, _ = mass.shape
    step, side = actions.T
    answer = flags[np.arange(n), side].astype(int)
    bit = (np.arange(4)[None, :] >> side[:, None]) & 1
    same = (bit == answer[:, None])[:, None, :]
    both = np.stack((same, ~same), axis=1)
    r = (mass[:, None] * both).sum(-1)
    assert r.shape == (n, 2, h)
    np.testing.assert_allclose(r.sum(1), 1, rtol=0, atol=1e-12)
    return r, both, np.arange(h)[None, None, :] >= step[:, None, None]


def condition(p, q, r, active, actions, mode):
    a = weight(r, MODES[mode])
    if mode == "binary":
        a = (r >= 0.5).astype(float)
    elif mode == "once":
        a = np.take_along_axis(a, actions[:, 0, None, None], axis=2)
    a = np.where(active, a, 0.0)
    pred = np.where(a == 1, q, p + a * (q - p))
    assert pred.min() >= 0 and pred.max() <= 1
    return pred, a


def audit(p, forecast, mass, both, active, e):
    likelihood = np.where(both, 1 - e, e)
    z = mass[:, None] * likelihood
    pred = (z * forecast[:, None]).sum(-1) / z.sum(-1)
    return np.where(active, pred, p)


def replay(raw, a, delivered):
    # One active value per history. -1 retracts the value for that history.
    assert np.isin(delivered, [-1, 0, 1]).all()
    step, side = a.T
    live = (np.arange(raw["base"].shape[1])[None, :] >= step[:, None]) & (
        delivered[:, None] >= 0
    )
    bit = np.maximum(delivered, 0)
    row = np.arange(len(a))
    pred = raw["conditional"][row, :, side, bit]
    state_bit = (np.arange(4)[None, :] >> side[:, None]) & 1
    likelihood = (state_bit == bit[:, None])[:, None, :]
    r = (raw["mass"] * likelihood).sum(-1)
    p = raw["base"]
    return np.where(live, p + weight(r, 1 / 16) * (pred - p), p)


def paths(raw, a, forecast):
    t, j = a.T
    p = raw["base"][:, None, :]
    q = err.branches(raw, a)
    r, both, active = evidence(raw["mass"], a, raw["flags"])
    out = {}
    for mode, e in MODES.items():
        pred, w = condition(p, q, r, active, a, mode)
        if mode not in ("binary", "once"):
            expected = audit(p, forecast, raw["mass"], both, active, e)
            np.testing.assert_allclose(expected, pred, atol=1e-9, rtol=0)
        if mode == "full":
            np.testing.assert_array_equal(pred, q)
        if mode == "neutral":
            np.testing.assert_array_equal(pred, np.broadcast_to(p, q.shape))
        if mode == PRIMARY:
            correct = raw["flags"][np.arange(len(j)), j].astype(int)
            delivered = 1 - correct
            np.testing.assert_array_equal(replay(raw, a, delivered), pred[:, 1])
            delivered.fill(-1)
            np.testing.assert_array_equal(replay(raw, a, delivered), raw["base"])
            delivered[:] = correct
            np.testing.assert_array_equal(replay(raw, a, delivered), pred[:, 0])
            stats = transitions(w, active)
        out[mode] = (((pred - raw["labels"][:, None, :]) ** 2).mean(2), j)
    assert ((t >= 0) & (t < q.shape[2])).all()
    return out, stats


def transitions(w, active):
    rise = (w[:, :, 1:] >= 0.5) & (w[:, :, :-1] < 0.5) & active[:, :, :-1]
    fall = (w[:, :, 1:] < 0.5) & (w[:, :, :-1] >= 0.5) & active[:, :, :-1]
    recovery = rise & np.maximum.accumulate(fall, axis=2)
    return {
        k: {
            "down": int(fall[:, i].sum()),
            "up": int(rise[:, i].sum()),
            "downHistories": int(fall[:, i].any(1).sum()),
            "recoveredHistories": int(recovery[:, i].any(1).sum()),
        }
        for i, k in enumerate(("signed", "inverted"))
    }


def gains(loss, other, masks, counts, detail):
    curves = err.by_domain(loss, other, masks)
    if detail:
        return {k: err.describe(v, counts) for k, v in curves.items()}
    return {
        k: {n: {"gain": float(v[sl].mean())} for n, sl in err.PANELS.items()}
        for k, v in curves.items()
    }


def recommend(rows):
    return all(
        r["gain"] >= 0.0005 and r["bounds"][0] > 0 and min(r["families"]) > 0
        for c in ("clean", "worst1")
        for r in rows[c].values()
    )


def evaluate(raw, previous):
    assert previous["basis"] == err.LOCK
    obj = trial.b.fresh.read(trial.data.DATA)
    assert (
        trial.digest(obj)
        == "e3be539db05ab40cfda4ba0bdc20be93c2a68d4892409359e723ec2923ad88f5"
    )
    state = trial.data.flatten(obj["entries"])
    np.testing.assert_array_equal(state["mass"], raw["mass"])
    counts = trial.trial.grade.draws()
    masks = {i: err.placement(32, i) for i in (1, 2)}
    out = {}
    for k, a in raw["policies"].items():
        variants, stats = paths(raw, a, state["forecast"])
        summary = {}
        for m, v in variants.items():
            comparisons = {}
            for tag, other in (("none", "neutral"), ("full", "full")):
                comparisons[tag] = gains(
                    v,
                    variants[other],
                    masks,
                    counts,
                    m == PRIMARY or k in ("off", "horizon"),
                )
            if m == "full":
                for kind, pair in comparisons["none"].items():
                    for n, d in pair.items():
                        prior = previous["policies"][k]["none"][kind][n]["gain"]
                        assert abs(d["gain"] - prior) < 1e-12
            summary[m] = comparisons
        out[k] = {
            "modes": summary,
            "transitions": stats,
            "recommend": recommend(summary[PRIMARY]["none"]),
        }
    return {"run": 1504, "basis": err.LOCK, "newTargets": 0, "policies": out}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("basis", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    prev = json.loads((trial.root / "rtm-autoresearch-1502-errors.json").read_bytes())
    trial.b.decoder.print_report(evaluate(err.inputs(args.basis), prev))
