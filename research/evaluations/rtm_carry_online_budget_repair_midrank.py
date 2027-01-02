"""R5302. Learn a paired confirmation threshold on the weaker weighted midrank."""

import json

import numpy as np
import rtm_carry_online_budget_repair_equal_mass as prior
import torch

REG = "cfa2caac76c0a765e5f505ed47240aa7874160b1"
LOCK = "1acf1cddf6b0d69799e8408f49af1f1b956f96b122ec7056b2512ac681a2fec7"
NAMES = ("internal", "direct", "conditional", "mean", "symmetric")


def ranks(gap, w):
    if (
        gap.shape != w.shape
        or gap.ndim != 1
        or w.min() < 0
        or w.sum() <= 0
        or not np.isfinite([gap, w]).all()
    ):
        raise ValueError("Invalid calibration")
    v, ix = np.unique(gap, return_inverse=True)
    mass = np.bincount(ix, w)
    c = np.r_[0.0, np.cumsum(mass)]
    return v, c / c[-1]


def rank(table, x):
    v, c = table
    return 0.5 * (c[np.searchsorted(v, x)] + c[np.searchsorted(v, x, side="right")])


def joint(x, y, tx, ty):
    ok = (x[..., 2] > 0) & (y[..., 2] > 0) & (x[..., 3] == y[..., 3])
    return np.where(ok, np.minimum(rank(tx, x[..., 2]), rank(ty, y[..., 2])), 0.0)


def calibrate(data):
    w = np.concatenate([a.ravel() / a.sum() for a, _, _ in data.values()])
    clean = {
        k: np.concatenate([v[k][..., 0, :].reshape(-1, 4) for _, v, _ in data.values()])
        for k in dict.fromkeys(k for j in range(5) for k in prior.keys(j))
    }
    tables = {k: ranks(v[:, 2], w) for k, v in clean.items()}
    key = prior.base.C, 0
    cuts = {}
    for k, x in clean.items():
        value = x[:, 2] if k == key else joint(x, clean[key], tables[k], tables[key])
        cuts[k] = [prior.quantile(value, w, b) for b in prior.BUDGETS]
    return tables, cuts


def evaluate(w, data, tables, cuts):
    key = prior.base.C, 0
    y = data[key]
    assert w.shape == (512, 9)
    out = np.zeros((3, 5, 16, 2, 3))
    for seed in range(5):
        for i, k in enumerate(prior.keys(seed)):
            x = data[k]
            score = x[..., 2] if k == key else joint(x, y, tables[k], tables[key])
            correct = x[..., 3] == np.array([0, 2, 1])
            correct[..., 0] = True
            for b, (cut, fraction, _) in enumerate(cuts[k]):
                choice = prior.accept(score, cut, fraction) * correct
                for h in range(16):
                    sl = slice(32 * h, 32 * h + 32)
                    for j, r in enumerate((0.01, 0.1)):
                        out[b, i, h, j] += prior.score(w[sl], choice[sl], r) / 5
    return out


@torch.no_grad()
def report():
    old = prior.old
    path = old.ctx.ROOT / "rtm-autoresearch-5301-repair-equal-mass.json"
    assert old.transfer.pred.sha(path) == LOCK
    ref = json.loads(path.read_text())
    tables, cuts = calibrate(prior.calibration())
    test, _, _ = prior.base.prepare()
    rows = {}
    wins = []
    error = 0.0
    for k, (w, d, _) in test.items():
        v = evaluate(w, d, tables, cuts)
        rows[k] = v.tolist()
        for j, s in enumerate(("rare", "frequent")):
            baseline = np.array(ref["blocks"][k][s])[:, 2, 0]
            error = max(error, float(abs(v[:, 2, :, j] - baseline).max()))
            g = v[1, :, :, j, 2].mean(1)
            if g[0] > g[1:].max() + 1e-12:
                wins.append(k + "/" + s)
    assert error < 1e-12
    return {
        "run": 5302,
        "source": LOCK,
        "registration": REG,
        "exploratory": True,
        "error": error,
        "methods": NAMES,
        "budgets": prior.BUDGETS,
        "rates": [0.01, 0.1],
        "metrics": prior.FIELDS,
        "calibration": {str(k): v for k, v in cuts.items()},
        "blocks": rows,
        "wins": wins,
        "pass": len(wins) == 8,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
