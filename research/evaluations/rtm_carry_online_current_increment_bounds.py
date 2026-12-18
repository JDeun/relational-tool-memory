"""R3105–3110. Feasibility certificates for graded trust after a verified reply."""

import json
import sys

import numpy as np
import rtm_carry_online_current_increment_delay as delay
import torch

trial, frozen = delay.trial, delay.frozen
SOURCE = delay.RESULT.with_name("rtm-autoresearch-3104-delay.json")
LEVELS = {"count": 9, "delivery": 18, "support": 36}
TOL = 1e-10


def groups(steps, stop, flips, chosen, b, corrected):
    ready, wrong, count = delay.timeline(steps, stop, flips, chosen)
    h, p = np.indices(stop.shape)
    arrival = steps[h, stop] + 2
    index = arrival.clip(max=63)
    before = b[h, p, index]
    shift = corrected[h, p, chosen, index] - before
    support = ready & (shift[..., None] * (b - before[..., None]) > 1e-12)
    cell = count + 9 * wrong
    return {"count": count, "delivery": cell, "support": cell + 18 * support}


def responses(a, q):
    # Maximum of a*x - q*x^2 over [0,1], independently per cell.
    assert (q >= 0).all()
    return np.divide(a, 2 * q, out=(a > 0).astype(float), where=q > 0).clip(0, 1)


def bounds(a, q, c, x, w):
    assert np.all((0 <= x) & (x <= 1)) and (w >= 0).all() and abs(w.sum() - 1) < 1e-12
    w = w / w.sum()
    gains = a @ x - q @ (x * x) - c
    z = responses(w @ a, w @ q)
    upper = w @ (a @ z - q @ (z * z) - c)
    assert gains.min() <= upper + 1e-13
    return float(gains.min()), float(upper), gains


def solve(a, q, c, limit=512):
    # Minimize an upper certificate by transferring mass between two constraints.
    # Every iterate is a valid bound, even when the search is inconclusive.
    w = np.ones(len(c)) / len(c)
    lower, upper = -np.inf, np.inf
    primal = np.zeros(a.shape[1])
    for i in range(limit):
        x = responses(w @ a, w @ q)
        lo, hi, g = bounds(a, q, c, x, w)
        # At a flat coordinate the best response can jump between endpoints.
        # Retain a convex combination as a possible primal witness.
        if i and min(upper, hi) >= -TOL and max(lower, lo) <= TOL:
            direction = x - primal
            left, right = 0.0, 1.0
            for _ in range(44):
                mid = (left + right) / 2
                v = primal + mid * direction
                j = (a @ v - q @ (v * v) - c).argmin()
                if (a[j] - 2 * q[j] * v) @ direction > 0:
                    left = mid
                else:
                    right = mid
            mix = (primal + left * direction).clip(0, 1)
            value = (a @ mix - q @ (mix * mix) - c).min()
            if value > lower:
                lower, primal = float(value), mix
        if lo > lower:
            lower, primal = lo, x.copy()
        if hi < upper:
            upper, dual = hi, w.copy()
        if (upper - lower < 1e-11) or (i >= 40 and (upper < -TOL or lower > TOL)):
            break
        take = int(np.argmax(np.where(w > 0, g, -np.inf)))
        give = int(g.argmin())
        if give == take:
            break
        da, dq, dc = a[give] - a[take], q[give] - q[take], c[give] - c[take]
        left, right = 0.0, w[take]
        wa, wq = w @ a, w @ q
        for _ in range(32):
            move = (left + right) * 0.5
            z = responses(wa + move * da, np.maximum(wq + move * dq, 0))
            if da @ z - dq @ (z * z) - dc <= 0:
                left = move
            else:
                right = move
        w[take] -= right
        w[give] += right
        w /= w.sum()
    lo, hi, g = bounds(a, q, c, primal, dual)
    status = "impossible" if hi < -TOL else "feasible" if lo > TOL else "open"
    return {
        "lower": lo,
        "upper": hi,
        "fractions": primal.tolist(),
        "weights": dual.tolist(),
        "gains": g.tolist(),
        "iterations": i + 1,
        "status": status,
    }


def aggregate(cell, size, mask, linear, square):
    w = trial.W[None, :, None] * mask[:, None, :] / mask.sum()

    def reduce(v):
        return np.bincount(cell.ravel(), weights=(v * w).ravel(), minlength=size)

    return reduce(linear), reduce(square)


def build(doc, steps, flips, y, masks, verified, prior):
    tables = {k: {name: [] for name in delay.NAMES} for k in LEVELS}
    checks = []
    keys = []
    for t, schedule in enumerate(frozen.SCHEDULES):
        p = dict(zip(trial.NAMES, doc["forecast"][t], strict=True))
        base = p["none"]
        cells = groups(steps, doc["stop"][t], flips, doc["choices"][t], base, verified)
        n, err = delay.prefix.audit(np.stack(list(cells.values()), -1), steps, flips)
        assert err == 0 and n > 0
        checks.append(n)
        for i, env in enumerate(("usual", "shifted")):
            s = slice(i * 128, (i + 1) * 128)
            for scope, mask in masks.items():
                key = f"{env}/{schedule}/{scope}"
                keys.append(key)
                for name in delay.NAMES:
                    d = p[name][s] - base[s]
                    linear = 2 * (y[s, None, :] - base[s]) * d
                    for k, size in LEVELS.items():
                        a, q = aggregate(cells[k][s], size, mask[s], linear, d * d)
                        total = prior["rows"][key]["now"][name]
                        assert abs((a - q).sum() - total) < 1e-13
                        if k == "delivery":
                            ix = np.arange(size)
                            for policy in delay.POLICIES:
                                route = policy[:-1]
                                eligible = {
                                    "all": np.ones(size, bool),
                                    "wrong": ix >= 9,
                                    "correct": ix < 9,
                                }[route]
                                kept = ~(eligible & (ix % 9 < int(policy[-1])))
                                assert (
                                    abs(
                                        (a - q)[kept].sum()
                                        - prior["rows"][key][policy][name]
                                    )
                                    < 1e-13
                                )
                        tables[k][name].append((a, q, total if scope == "all" else 0.0))
    return keys, tables, checks


def report(lock):
    assert trial.seal.sha(SOURCE) == lock
    prior = json.loads(SOURCE.read_text())
    _, doc, y, masks, steps, flips = delay.load(prior["source"])
    with np.load(frozen.data.PATH) as inputs:
        keys, tables, checks = build(
            doc, steps, flips, y, masks, inputs["verified"], prior
        )
    assert len(set(keys)) == len(keys) == 24
    results = {}
    for level, group in tables.items():
        results[level] = {}
        for name, data in group.items():
            a, q, c = map(np.array, zip(*data, strict=True))
            out = solve(a, q, c)
            out.update(linear=a.tolist(), penalty=q.tolist(), target=c.tolist())
            results[level][name] = out
    return {
        "run": 3110,
        "source": lock,
        "results": results,
        "keys": keys,
        "prefix": checks,
        "tolerance": TOL,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(report(sys.argv[1]), sort_keys=True, indent=2, allow_nan=False))
