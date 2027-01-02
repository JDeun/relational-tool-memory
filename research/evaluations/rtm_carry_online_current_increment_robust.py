"""R3125–3129. Fit robust shared trust fractions on historical panels only."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_table_score as score
import torch

train, b = score.train, score.b
prev, frozen = train.prev, score.frozen
PENALTY = (1 / 16) / 163840


def collect(lock):
    assert train.trial.seal.sha(score.TABLE) == lock
    ref = json.loads(score.TABLE.read_text())
    assert ref["source"] == frozen.LOCK
    docs = frozen.weights()
    data, features = frozen.first.prior.materials()
    totals = {k: np.zeros((24, 2, size)) for k, size in train.LEVELS.items()}
    den = np.zeros(24)
    keys = [
        f"{env}/{schedule}/{scope}"
        for schedule in frozen.SCHEDULES
        for env in ("usual", "shifted")
        for scope in prev.bounds.PHASES
    ]
    for i, n in enumerate(prev.TRIALS):
        original, base, y, masks, steps, flips = data[i][0][1]
        d, stops, _, choices, key = prev.read.panels.archive.inputs(n)
        assert ref["trials"][str(n)] == key
        pred = train.baseline(n, docs, features[i], original, base)
        h, p = np.indices(flips.shape)
        for t, schedule in enumerate(frozen.SCHEDULES):
            selected = choices[h, p, stops[t]]
            cells = train.indicators(
                steps, stops[t], flips, selected, base, d["verified"]
            )
            diff = pred[:, t] - base
            lin = 2 * (y[:, None, :] - base) * diff
            square = diff**2
            for j, env in enumerate(("usual", "shifted")):
                s = slice(128 * j, 128 * (j + 1))
                for phase, mask in zip(prev.bounds.PHASES, masks, strict=True):
                    k = keys.index(f"{env}/{schedule}/{phase}")
                    den[k] += mask[s].sum()
                    for name, size in train.LEVELS.items():
                        stats = b.aggregate(
                            cells[name][s], size, mask[s], lin[s], square[s]
                        )
                        totals[name][k] += np.asarray(stats) * mask[s].sum()
    overall = np.array([k.endswith("/all") for k in keys])
    assert den[overall].sum() == 163840 and (den > 0).all()
    errors = []
    inputs = {}
    for name, raw in totals.items():
        prior = ref["tables"][name]
        for field, v in zip(("linear", "square"), raw[overall].sum(0), strict=True):
            errors.append(float(abs(v - prior[field]).max()))
        a, q = (raw / den[:, None, None]).transpose(1, 0, 2)
        c = (a - q).sum(1) * overall
        for k, g in zip(keys, (a - q).sum(1), strict=True):
            row = docs[0]["rows"][k]
            assert abs(row["means"]["noExtra"][0] - g) < 1e-12
        inputs[name] = a, q, c, np.array(prior["fractions"]["main"])
    assert max(errors) < 1e-10
    return keys, inputs, den, max(errors)


def regularized(a, q, c, scale):
    return a + 2 * scale, q + scale, c + scale * a.shape[1]


def fit(a, q, c, limit=800):
    a, q, c = regularized(a, q, c, PENALTY)
    w = np.ones(len(c)) / len(c)
    lower, upper = -np.inf, np.inf
    for i in range(limit):
        wa, wq = w @ a, w @ q
        x = b.responses(wa, wq)
        g = a @ x - q @ (x * x) - c
        if g.min() > lower:
            lower, primal = g.min(), x.copy()
        if w @ g < upper:
            upper, dual = w @ g, w.copy()
        if upper - lower < 1e-10:
            break
        take = np.where(w > 0, g, -np.inf).argmax()
        give = g.argmin()
        if take == give:
            break
        da, dq, dc = a[give] - a[take], q[give] - q[take], c[give] - c[take]
        left, right = 0.0, w[take]
        for _ in range(32):
            step = (left + right) / 2
            z = ((wa + step * da) / (2 * (wq + step * dq))).clip(0, 1)
            if da @ z - dq @ (z * z) - dc <= 0:
                left = step
            else:
                right = step
        w[take] -= right
        w[give] += right
        w /= w.sum()
    low, high, _ = b.bounds(a, q, c, primal, dual)
    assert abs(low - lower) < 1e-13 and abs(high - upper) < 1e-13
    return primal, dual, low, high, i + 1


def report(lock):
    keys, terms, den, error = collect(lock)
    tables = {}
    for level, (a, q, c, old) in terms.items():
        x, w, lo, hi, n = fit(a, q, c)
        g = a @ x - q @ (x * x) - c
        after = float(g.min() - PENALTY * ((1 - x) ** 2).sum())
        assert abs(after - lo) < 1e-12
        constraints = [
            {
                "target": float(t),
                "entries": [
                    [int(i), float(u[i]), float(v[i])]
                    for i in np.flatnonzero((u != 0) | (v != 0))
                ],
            }
            for u, v, t in zip(a, q, c, strict=True)
        ]
        tables[level] = {
            "fractions": x.tolist(),
            "lower": lo,
            "upper": hi,
            "iterations": n,
            "weights": w.tolist(),
            "gains": g.tolist(),
            "previous": (a @ old - q @ (old * old) - c).tolist(),
            "constraints": constraints,
            "activeCells": int((q.sum(0) > 0).sum()),
        }
    return {
        "run": 3129,
        "source": lock,
        "tables": tables,
        "penalty": PENALTY,
        "keys": keys,
        "counts": den.tolist(),
        "maxError": error,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, allow_nan=False))
