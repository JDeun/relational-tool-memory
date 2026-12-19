"""R5301. Compare correction power at equal weighted false edits on the archive."""

import json
from unittest.mock import patch

import numpy as np
import rtm_carry_online_budget_repair_signal as base
import torch

REG = "9e8c09741e15edd96eafec715edad4890e628a5d"
LOCK = "324a2ec2de25c05177a284cfbb93c08b0cb239476c76131e664c045d730d1d11"
old = base.old
BUDGETS = (0.0005, 0.001, 0.002)
NAMES = (base.I, base.D, base.C, base.A, base.B)
FIELDS = ("false", "recover", "gain")


def accept(gap, cut, fraction):
    return (gap > cut).astype(float) + fraction * (gap == cut)


def quantile(gap, w, budget):
    if (
        gap.ndim != 1
        or gap.shape != w.shape
        or not np.isfinite([gap, w]).all()
        or w.min() < 0
        or w.sum() <= 0
        or not 0 < budget <= 1
    ):
        raise ValueError("Invalid archive or budget")
    w = w / w.sum()
    values, ix = np.unique(-gap, return_inverse=True)
    mass = np.bincount(ix, w)
    target = min(float(w[gap > 0].sum()), budget)
    if target < budget:
        cut, fraction = 0.0, 0.0
    else:
        valid = (values < 0) & (mass > 0)
        s = np.cumsum(mass[valid])
        k = min(np.searchsorted(s, budget), len(s) - 1)
        cut = float(-values[valid][k])
        fraction = float(
            np.clip((budget - (s[k - 1] if k else 0)) / mass[valid][k], 0, 1)
        )
    actual = float(w @ accept(gap, cut, fraction))
    assert abs(actual - target) < 1e-12
    return cut, fraction, actual


def keys(seed):
    return [(n, 0 if n == base.C else seed) for n in NAMES]


def calibration():
    x, signals, _, _ = old.ctx.train_rows()
    model = old.ctx.fit(x, signals, True)
    score = old.margin.scores

    def all_scores(m, rows, z):
        return {**score(m, rows, z), **base.controls(m, rows, z)}

    dummy = {n: [0.0] * 5 for n in (*NAMES, base.COMMON, base.cons.model(1, "I"))}
    with patch.object(old.margin, "scores", all_scores):
        cal, _ = base.margin.records(model, dummy, True)
    return cal


def fit():
    cal = calibration()
    out = {}
    for key in dict.fromkeys(k for j in range(5) for k in keys(j)):
        w = np.concatenate([a.ravel() / a.sum() for a, _, _ in cal.values()])
        g = np.concatenate([d[key][..., 0, 2].ravel() for _, d, _ in cal.values()])
        out[key] = [quantile(g, w, b) for b in BUDGETS]
    return out


def score(w, proposal, r):
    assert abs(w.sum() - 16) < 1e-12
    f = (w * proposal[..., 0]).sum() / 16
    hit = (w * (proposal[..., 1] + proposal[..., 2])).sum() / 32
    return np.array([f, hit, r * hit - (1 - r) * f])


def compute(w, data, sample, r, rules, tables):
    idx, route, u, side = sample
    received = np.where(u < r, side, 0)
    vals = np.zeros((len(BUDGETS), len(NAMES), 2, 16, 3))
    original = np.zeros((2, 16, 3))
    for j in range(5):
        c = base.COMMON, j
        common = base.prev.thresholds(
            data[c][idx, route, received], (*rules[c][:3], np.arange(161))
        )
        for h in range(16):
            sl = slice(h * 32, h * 32 + 32)
            y = data[c][sl]
            ids = common[:, h]
            cuts = rules[c][3][ids]
            support = np.searchsorted(np.sort(cuts), y[..., 2]) / len(cuts)
            for i, key in enumerate(keys(j)):
                x = data[key][sl]
                if i < 2:
                    original[i, h] += (
                        base.prev.integrate(w[sl], r, x, y, rules[key][3][ids], cuts)
                        / 5
                    )
                # A correction helps on rotations 1 or 2 only for the exact inverse.
                correct = x[..., 3] == np.array([0, 2, 1])
                correct[..., 0] = True
                confirm = (x[..., 3] == y[..., 3]) * support
                for k, (cut, fraction, _) in enumerate(tables[key]):
                    active = accept(x[..., 2], cut, fraction) * correct
                    vals[k, i, 0, h] += score(w[sl], active, r) / 5
                    vals[k, i, 1, h] += score(w[sl], active * confirm, r) / 5
    return vals, original


@torch.no_grad()
def report():
    p = old.ctx.ROOT / "rtm-autoresearch-5300-repair-signal.json"
    assert old.transfer.pred.sha(p) == LOCK
    ref = json.loads(p.read_text())
    fit_tables = fit()
    test, rules, _ = base.prepare()
    results = {}
    error = 0.0
    wins = []
    for key, (w, data, err) in test.items():
        sample = old.draw(err, old.SEEDS[0 if key.startswith("usual/") else 1])
        results[key] = {}
        for s, r in [("rare", 0.01), ("frequent", 0.10)]:
            vals, prior = compute(w, data, sample, r, rules, fit_tables)
            error = max(
                error, float(abs(prior - np.array(ref["blocks"][s][key])[:2]).max())
            )
            results[key][s] = vals.tolist()
            if s == "rare":
                m = vals[1].mean(-2)
                if (
                    m[0, 0, 1] > m[1:, 0, 1].max() + 1e-12
                    and m[0, 1, 2] > m[1:, 1, 2].max() + 1e-12
                ):
                    wins.append(key)
    assert error < 1e-12
    return {
        "run": 5301,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "budgets": BUDGETS,
        "metrics": FIELDS,
        "methods": NAMES,
        "modes": ["single", "confirmed"],
        "error": error,
        "draws": old.TRIALS,
        "seeds": old.SEEDS,
        "calibration": {str(k): v for k, v in fit_tables.items()},
        "wins": wins,
        "pass": len(wins) == 4,
        "blocks": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
