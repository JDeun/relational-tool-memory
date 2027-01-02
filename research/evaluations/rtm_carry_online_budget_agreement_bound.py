"""R5295. Bound what any fixed table of current evidence could achieve."""

import json

import numpy as np
import rtm_carry_online_budget_agreement_blend as trial
import rtm_carry_online_budget_direct_anchor as prior
import torch

REG = "407e883813cca49c62e5fcb50a3e7cc9b711050e"
ROOT = prior.f.ROOT
FIXED = ROOT / "rtm-autoresearch-5293-constant-blend.json"
LEARNED = ROOT / "rtm-autoresearch-5294-agreement-transfer.json"
LOCKS = [
    "355361440496c8340c3f8f25420d924f3d5e9121f1afaf068135893a2c9aa861",
    "0c339b8c3a5e62fef9628444b921efc9cbc63ec235b7cafb97352875e90afadd",
]


def evaluate(matrix, t):
    return matrix @ np.r_[1.0, t, t * t]


def maximize(row):
    # Maximize c + b'x + a'(x*x) on the box, including convex cells.
    b, a = np.split(row[1:], 2)
    t = (b + a > 0).astype(float)
    concave = a < 0
    t[concave] = np.clip(-b[concave] / (2 * a[concave]), 0, 1)
    return t


def solve(system):
    names = list(system)
    mat = np.stack(list(system.values())) * 1e6
    assert mat.ndim == 2 and mat.shape[1] % 2
    size = len(mat)
    dims = (mat.shape[1] - 1) // 2
    lower = -np.inf
    upper = np.inf

    def check(t):
        nonlocal lower, best
        val = evaluate(mat, t).min()
        if val > lower:
            lower = val
            best = t.copy()

    best = None
    for v in [0.0, 0.5, 1.0]:
        check(np.full(dims, v))

    # Every simplex vector yields a certificate, independent of solver convergence.
    def certify(w):
        nonlocal upper, dual
        w = w / w.sum()
        z = w @ mat
        x = maximize(z)
        val = evaluate(z, x)
        if val < upper:
            upper = val
            dual = w.copy()
        return x

    dual = None
    for row in np.eye(size):
        certify(row)
    w = np.ones(size) / size
    avg = np.zeros(dims)
    for it in range(1000):
        t = certify(w)
        avg += (t - avg) * 2 / (it + 2)
        check(t)
        check(avg)
        if upper < -1e-6 or lower > 1e-6 or upper - lower < 1e-8:
            break
        g = evaluate(mat, t)
        # Frank-Wolfe step, using a bounded derivative search.
        d = -w
        d[g.argmin()] += 1
        direction = d @ mat
        z = w @ mat
        lo, hi = 0.0, 1.0
        for _ in range(18):
            r = (lo + hi) / 2
            if evaluate(direction, maximize(z + r * direction)) < 0:
                lo = r
            else:
                hi = r
        w = w + ((lo + hi) / 2) * d
        w /= w.sum()
    assert dual.min() >= 0 and abs(dual.sum() - 1) < 1e-12
    # Recompute both witnesses using separate polynomial sums and endpoints.
    c, b, a = mat[:, 0], mat[:, 1 : 1 + dims], mat[:, 1 + dims :]
    low = c + ((b + a * best) * best).sum(1)
    top = dual @ c
    for j in range(dims):
        u, v = dual @ b[:, j], dual @ a[:, j]
        opts = [0.0, u + v]
        if v and 0 < -u / (2 * v) < 1:
            opts.append(-u * u / (4 * v))
        top += max(opts)
    assert (
        abs(top - upper) < 1e-8
        and abs(low.min() - lower) < 1e-8
        and lower <= upper + 1e-8
    )
    return {
        "lower": float(low.min() * 1e-6),
        "upper": float(top * 1e-6),
        "decision": "impossible"
        if top < -1e-6
        else "possible"
        if low.min() > 1e-6
        else "open",
        "table": best.tolist(),
        "active": names[int(low.argmin())],
        "dual": {k: float(x) for k, x in zip(names, dual, strict=True) if x > 0},
        "steps": it + 1,
    }


class Collect:
    def __init__(self):
        self.parts = {}
        self.seen = set()

    def __call__(self, i, name, j, k, pred, y, one, w, masks, obs):
        token = (i, name, j, k)
        assert token not in self.seen
        self.seen.add(token)
        ix, _, _, shared, _, fixed = obs
        keys = trial.evidence(shared, fixed)
        h, b, t = ix
        np.testing.assert_array_equal(pred[0, 7, h, b, t], fixed)
        diff = pred[:, :, h, b, t] - fixed
        linear = 2 * (y[h, t] - fixed) * diff.mean(0)
        square = -(diff**2).mean(0)
        for e, env in enumerate(prior.risk.ENVS):
            sl = slice(e * 128, (e + 1) * 128)
            for part, mask in masks.items():
                key = f"{env}/{name}/{part}"
                good = (h // 128 == e) & mask[h, t]
                wt = w[h[good], b[good]] / (20 * mask[sl].sum())
                dst = self.parts.setdefault(key, np.zeros((2, 9, 49)))
                for col in trial.MIX:
                    dst[j, col, 1:25] += np.bincount(
                        keys[good], wt * linear[col, good], minlength=24
                    )
                    dst[j, col, 25:] += np.bincount(
                        keys[good], wt * square[col, good], minlength=24
                    )

    def finalize(self, fixed, learned):
        assert len(self.seen) == 80 and len(self.parts) == 24
        error = 0.0
        t = np.array(learned["rates"])
        for key, v in self.parts.items():
            old = np.array(fixed["coefficients"][key])
            end = old.sum(2)
            v[:, :, 0] = end
            for col in trial.MIX:
                v[:, col, 0] = old[:, col, 0]
                abc = np.stack(
                    [v[:, col, 0], v[:, col, 1:25].sum(1), v[:, col, 25:].sum(1)],
                    axis=1,
                )
                error = max(error, float(abs(abc - old[:, col]).max()))
            err = abs(evaluate(v, t) - learned["means"][key]).max()
            error = max(error, float(err))
        assert error < 1e-12, error
        return self.parts, error


def constraints(coefs, indices, full):
    rows = {}
    for j in indices:
        for k, arr in coefs.items():
            x = arr[j]
            overall = k.endswith("/all")
            ids = [5]
            if overall:
                ids.extend([6, 7])
                if full:
                    ids.extend([1, 2, 3, 4, 8])
            for i in ids:
                v = x[0] - x[i]
                v[0] += -1e-14 if overall else 1e-14
                rows[f"{prior.ARMS[j]}/{k}/{prior.NAMES[i]}"] = v
    assert len(rows) == len(indices) * (52 if full else 32)
    return rows


def report():
    assert [prior.f.pred.sha(p) for p in [FIXED, LEARNED]] == LOCKS
    fixed, learned = [json.loads(p.read_text()) for p in [FIXED, LEARNED]]
    obs = Collect()
    replay = prior.report(observer=obs)
    assert replay["predictions"] == learned["original"]
    coeff, err = obs.finalize(fixed, learned)
    results = {}
    for name, idx in zip([*prior.ARMS, "shared"], [(0,), (1,), (0, 1)], strict=True):
        results[name] = {
            k: solve(constraints(coeff, idx, full))
            for k, full in [("base", False), ("full", True)]
        }
    return {
        "run": 5295,
        "registration": REG,
        "exploratory": True,
        "sources": LOCKS,
        "error": err,
        "arms": prior.ARMS,
        "methods": prior.NAMES,
        "coefficients": {k: v.tolist() for k, v in coeff.items()},
        "results": results,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(1)
    print(json.dumps(report(), sort_keys=True, allow_nan=False))
