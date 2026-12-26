"""R1511. Causal, branch-symmetric budgets for the effect of one receipt."""

import argparse
from pathlib import Path

import numpy as np
import rtm_trust_receipt_transfer as cross
import torch

err = cross.err
adaptive = cross.m.adaptive
BUDGETS = (0.256, 0.512, 1.024, 2.048)
PRIMARY = "paced-0.512"


def potential(raw, actions):
    """Build both possible delivered values, without looking up the actual flags."""
    assert "flags" not in raw and "labels" not in raw
    n, h = raw["base"].shape
    rows = np.arange(n)
    step, side = actions.T
    assert np.all((0 <= step) & (step < h)) and np.isin(side, [0, 1]).all()
    q = raw["conditional"][rows, :, side, :].transpose(0, 2, 1)
    match = ((np.arange(4)[None, :] >> side[:, None]) & 1).astype(bool)
    r = np.stack(
        [(raw["mass"] * mask[:, None, :]).sum(-1) for mask in (~match, match)], 1
    )
    active = np.arange(h)[None, None, :] >= step[:, None, None]
    base = raw["base"][:, None, :]
    return np.where(active, base + adaptive.weight(r, 1 / 16) * (q - base), base)


def scale(cost, step, cap, paced):
    n, h = cost.shape
    assert np.isfinite(cost).all() and cost.min() >= 0 and cap >= 0
    assert step.shape == (n,) and np.all((step >= 0) & (step < h))
    elapsed = np.maximum(0, np.arange(h)[None, :] + 1 - step[:, None])
    released = cap * elapsed / (h - step[:, None]) if paced else cap * (elapsed > 0)
    spent = np.zeros(n)
    fraction = np.ones_like(cost, dtype=float)
    for j in range(h):
        available = np.maximum(0.0, released[:, j] - spent)
        need = cost[:, j]
        over = need > available
        fraction[over, j] = available[over] / need[over]
        spent += fraction[:, j] * need
        assert np.all(spent <= released[:, j] + 1e-13)
    return fraction


def limit(base, pred, step, cap, paced):
    cost = 2 * np.abs(pred[:, 0] - pred[:, 1])
    fraction = scale(cost, step, cap, paced)
    p = base[:, None]
    out = p + fraction[:, None] * (pred - p)
    assert np.all((out >= 0) & (out <= 1))
    spent = 2 * np.abs(out[:, 0] - out[:, 1]).sum(1)
    assert spent.max() <= cap + 1e-12
    return out


def replay(base, pred, reply):
    assert np.isin(reply, [-1, 0, 1]).all()
    return np.where(
        reply[:, None] < 0, base, pred[np.arange(len(base)), reply.clip(0, 1)]
    )


def order(base, pred, bit):
    wrong = replay(base, pred, 1 - bit)
    original = replay(base, pred, bit)
    np.testing.assert_array_equal(replay(base, pred, np.full_like(bit, -1)), base)
    return np.stack((original, wrong), 1)


def forecasts(raw):
    base = raw["base"]
    observed = {k: raw[k] for k in ("base", "mass", "conditional")}
    preds = {}
    for k in cross.KEYS:
        a = raw["policies"][k]
        step, side = a.T
        pred = potential(observed, a)
        bit = raw["flags"][np.arange(len(a)), side].astype(int)
        forecasts = {"adaptive": order(base, pred, bit)}
        np.testing.assert_array_equal(
            forecasts["adaptive"][:, 0], adaptive.replay(raw, a, bit)
        )
        for cap in BUDGETS:
            for label in ("front", "paced"):
                out = limit(base, pred, step, cap, label == "paced")
                forecasts[f"{label}-{cap}"] = order(base, out, bit)
        preds[k] = forecasts
    return preds


def comparator():
    masks = {j: err.placement(32, j) for j in (1, 2)}
    draws = err.trial.trial.grade.draws()

    def compare(left, right):
        return adaptive.gains(left, right, masks, draws, True)

    return compare


def losses(raw, preds):
    y = raw["labels"][:, None]
    none = np.broadcast_to(raw["base"][:, None], (len(y), 2, y.shape[-1]))
    baseline = (((none - y) ** 2).mean(-1), np.zeros(len(y), int))
    arms = {
        k: {
            mode: (((p - y) ** 2).mean(-1), raw["policies"][k][:, 1])
            for mode, p in variants.items()
        }
        for k, variants in preds.items()
    }
    return arms, baseline


def score(raw, preds):
    arms, none = losses(raw, preds)
    compare = comparator()
    both = {}
    for mode in arms["horizon"]:
        rows = {k: compare(a[mode], none) for k, a in arms.items()}
        left = arms["horizon"][mode]
        refs = {k: compare(left, v[mode]) for k, v in arms.items() if k != "horizon"}
        if mode != "adaptive":
            refs["unlimited"] = compare(left, arms["horizon"]["adaptive"])
            cap = float(mode.split("-")[1])
            for row in rows.values():
                for name in err.PANELS:
                    clean = np.asarray(row["clean"][name]["byCohort"])
                    for b in (1, 2):
                        worst = np.asarray(row[f"worst{b}"][name]["byCohort"])
                        assert (clean - worst <= cap * b / 1024 + 1e-12).all()
        passed = {k: adaptive.recommend(v) for k, v in rows.items()}
        both[mode] = {
            "vsNone": rows,
            "matched": refs,
            "recommend": passed,
            "support": passed["horizon"]
            and all(map(adaptive.recommend, refs.values())),
        }
    return both


def run(raw):
    preds = forecasts({k: v for k, v in raw.items() if k != "labels"})
    hashes = {
        k: {mode: err.trial.digest(p.tolist()) for mode, p in variants.items()}
        for k, variants in preds.items()
    }
    return {
        "run": 1511,
        "basis": err.LOCK,
        "newTargets": 0,
        "primary": PRIMARY,
        "predictionHashes": hashes,
        "results": score(raw, preds),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("basis", type=Path)
    torch.set_num_threads(1)
    err.trial.b.decoder.print_report(run(err.inputs(parser.parse_args().basis)))
