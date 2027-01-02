"""Certify the reach of hypothesis weights with a frozen conditional answer table."""

import json
from itertools import combinations

from rtm_repair_memodaydory_glaciercreekwren import (
    PATHS,
    State,
    a,
    forward,
    intervention,
    like,
    play,
    readers,
    restoration,
    track,
    train,
    trial,
)

SEEDS = range(336101001, 336101009)

import numpy as np

TOL = 1.01e-10


def vertices(A):
    # A has three rows, one per rival. Include the simplex corners.
    lines = np.vstack((np.eye(3), A.T))
    scale = np.abs(lines).max(1)
    lines = lines[scale > 0] / scale[scale > 0, None]
    ii, jj = np.array(list(combinations(range(len(lines)), 2))).T
    raw = np.cross(lines[ii], lines[jj])
    raw = raw[np.abs(raw.sum(1)) > 1e-14]
    v = raw / raw.sum(1, keepdims=True)
    v = np.maximum(0.0, v[v.min(1) >= -1e-12])
    v = v / v.sum(1, keepdims=True)
    assert len(v) >= 3
    return v


def allocate(A, dual, lower, floor):
    # With some w fixed, the remaining dual only loses dividing lines.
    coefficients = dual @ A
    best = np.maximum(coefficients, lower * coefficients)
    total = best.sum(1)
    n = A.shape[1]
    w = np.ones(n)
    for i in range(n):
        others = total - best[:, i]
        c = coefficients[:, i]
        positive = c > 0
        negative = c < 0
        lo = max(
            lower,
            float(np.max((floor - others[positive]) / c[positive], initial=lower)),
        )
        hi = min(
            1.0, float(np.min((floor - others[negative]) / c[negative], initial=1.0))
        )
        if lo > hi + 1e-10:
            return None
        w[i] = np.clip((lo + hi) / 2, lower, 1.0)
        total = others + c * w[i]
    return w


def test_target(p, C, j, span):
    # Return only certified decisions. None denotes unrestricted positive ratios.
    assert C.shape == (len(p), 4) and p.min() >= 0 and abs(p.sum() - 1.0) < 1e-10
    keep = p > 0
    p, C = p[keep], C[keep]
    B = (C[:, [j]] - np.delete(C, j, axis=1)).T
    A = B * p
    lower = 0.0 if span is None else float(np.exp(-span))
    assert 0 <= lower <= 1.0
    dual = vertices(A)
    b = dual @ A
    limits = np.maximum(b, lower * b).sum(1)
    cut = int(limits.argmin())
    if limits[cut] < -TOL:
        # Denominator <=1, so all feasible normalized margins are also negative.
        return -1, dual[cut], float(limits[cut])
    if span is None:
        sep = vertices(B + 2 * TOL)
        upper = (sep @ B).max(1)
        z = int(upper.argmin())
        if upper[z] < -TOL:
            return -1, sep[z], float(upper[z])
    if limits[cut] > TOL:
        w = allocate(A, dual, lower, limits[cut] / 2)
        if w is not None and np.all(w >= lower) and w.max() <= 1.0:
            # Ensure strict positivity for an unrestricted witness.
            if w.min() == 0:
                w = np.maximum(w, 1e-15)
            y = (w * p) @ C / (w @ p)
            gap = y[j] - np.delete(y, j).max()
            if gap > TOL:
                return 1, w, float(gap)
    return 0, None, float(limits[cut])


# Independent primal enumeration for the closed box objective.
# A is a (3,n) array of probability-mass weighted target-minus-rival differences.
from itertools import product


def primal_box(A, lower):
    n = A.shape[1]
    assert A.shape == (3, n) and 0 <= lower <= 1
    best = -np.inf
    winner = None
    for d in range(min(n, 2) + 1):
        values = np.asarray(list(product((lower, 1.0), repeat=n - d)), dtype=float)
        for free in combinations(range(n), d):
            fixed = sorted(set(range(n)) - set(free))
            q = values @ A[:, fixed].T
            for rows in combinations(range(3), d + 1):
                keep = np.asarray(rows)
                if d:
                    # Distinct active competitors must tie on the lower envelope.
                    k = A[keep[1:]][:, free] - A[keep[0], list(free)][None]
                    if np.max(abs(k)) == 0 or np.linalg.cond(k) > 1e12:
                        continue
                    diff = q[:, [keep[0]]] - q[:, keep[1:]]
                    vals = diff @ np.linalg.inv(k).T
                    valid = ((vals >= lower - 1e-10) & (vals <= 1 + 1e-10)).all(1)
                    if not valid.any():
                        continue
                    vals = np.clip(vals[valid], lower, 1.0)
                    total = q[valid] + vals @ A[:, free].T
                else:
                    valid = np.ones(len(q), dtype=bool)
                    total = q
                margins = total.min(1)
                j = int(np.argmax(margins))
                if margins[j] > best:
                    w = np.empty(n)
                    w[fixed] = values[valid][j]
                    if d:
                        w[list(free)] = vals[j]
                    best = float(margins[j])
                    winner = w
    assert abs(best - (A @ winner).min()) < 1e-10
    # A feasible primal margin is a lower bound. Verify against the dual
    # upper bound before calling it optimal, even if a nearly singular solve was skipped.
    return best, winner


def crosscheck_box(A, lower):
    best, w = primal_box(A, lower)
    rows = vertices(A)
    b = rows @ A
    bound = np.maximum(b, b * lower).sum(1)
    dual = float(bound.min())
    assert np.all(w >= lower) and np.all(w <= 1)
    assert abs(best - dual) < 1e-10
    return best, dual


def certify(p, C, j, span, check):
    sign, w, margin = test_target(p, C, j, span)
    B = (C[:, [j]] - np.delete(C, j, axis=1)).T
    lower = 0.0 if span is None else float(np.exp(-span))
    err = None
    if check:
        best, dual = crosscheck_box(p * B, lower)
        err = abs(best - dual)
    keep = p > 0
    if sign < 0:
        assert w.min() >= 0 and abs(w.sum() - 1) < 1e-12
        lam = w.astype(np.longdouble)
        b = (lam / lam.sum()) @ B[:, keep].astype(np.longdouble)
        if span is None:
            assert b.max() < -TOL
        else:
            t = b * p[keep].astype(np.longdouble)
            assert np.maximum(t, t * lower).sum() < -TOL
    elif sign > 0:
        assert w.min() > 0 and w.min() >= lower and w.max() <= 1
        wp = w * p[keep]
        assert wp.sum() > 0
        y = wp @ C[keep] / wp.sum()
        assert a.q.rank(y) == j and y[j] - np.delete(y, j).max() > TOL
    assert np.isfinite(margin)
    return sign, err


def bounds(g, entry, check=False):
    row, mask, pack = entry[:3]
    joint = g.p * like(row, mask)[None]
    _, _, p, C = a.encode(
        joint / joint.sum(), g.p.sum((1, 2, 3)), joint.sum(), pack[2], mask
    )
    assert np.all((p == 0) | (p >= 1e-100)) and np.isfinite(C).all() and C.min() >= 0
    assert abs(C[p > 0].sum(1) - 1).max() < 1e-10
    h = g.h[:, 0].copy()
    y = g.see(row, mask, pack)
    assert a.snapshot(g, y, g.h) == entry[4]
    assert abs(p @ C - entry[3]["adjust"]).max() < 1e-10
    scores = 4 * g.gain * h
    w = p * np.exp(scores - scores.max())
    assert abs(w @ C / w.sum() - y).max() < 1e-10
    span = float(np.ptp(scores))
    assert 0 <= span <= 3.2 + 1e-12
    signs = []
    errors = []
    for width in (span, 3.2, None):
        layer = []
        for j in range(4):
            sign, err = certify(p, C, j, width, check)
            layer.append(sign)
            if check:
                errors.append(err)
        signs.append(layer)
    for seq in zip(*signs, strict=True):
        assert all(not (x == 1 and y == -1) for x, y in combinations(seq, 2))
    return {"verdicts": signs, "span": span, "errors": errors}


def classify(entry, rec):
    row = entry[0]
    gold = list(row[4]).index(row[1].checked)
    base = int(a.q.rank(entry[3]["adjust"]))
    model = int(a.q.rank(entry[3]["memory"]))
    assert all(v[base] != -1 and v[model] != -1 for v in rec["verdicts"])
    rec.update(
        base=int(base == gold),
        hit=int(model == gold),
        target=[x[gold] for x in rec["verdicts"]],
    )
    return rec


def run(
    seed,
    k,
    kind,
    interrupt,
    coef,
    flips,
    models,
    select=a.choose,
    allow=a.surprise,
    transform=None,
    observer=None,
    acquire=a.observations,
    **kw,
):
    pattern, ar, logs, p, base, checks, details = acquire(
        seed, k, kind, interrupt, coef, flips, models, select, allow
    )
    t, actions, _forecasts, _values, _mass = details or (
        -1,
        {key: -1 for key in a.PICKS},
        {},
        {},
        None,
    )
    seq, control = trial(ar, p, models, base, checks, details, "calculator", transform)
    secondary, _ = trial(ar, p, models, base, checks, details, "memory", transform)
    skip, _ = play(ar, p, models, base, False)
    for j, (e, f, b) in enumerate(zip(seq, secondary, skip, strict=True)):
        for key in a.READERS:
            if j < t or actions["calculator"] == actions["memory"]:
                assert np.array_equal(e[3][key], f[3][key])
            if j < t or t < 0:
                assert np.array_equal(e[3][key], b[3][key])
            e[3]["other_" + key] = f[3][key]
            e[3]["skip_" + key] = b[3][key]
    intervention(p, ar, models, seq, t)
    revised = restoration(ar, flips, coef, models, seq)
    error = a.duplicate(p, ar, seq, models, PATHS, forward)
    g = readers(ar, p, models, False)["memory"]
    detail = track(seq, g, models)
    probe = readers(ar, p, models, False)["memory"]
    pending = [bounds(probe, entry, k == 0 and j == 5) for j, entry in enumerate(seq)]
    routes = {tag: (0, tag) for tag in seq[0][3]}
    out, rows = a.score([(logs, seq)], routes)
    detail["bounds"] = [
        classify(entry, rec) for entry, rec in zip(seq, pending, strict=True)
    ]
    windows = {
        "before": rows if t < 0 else rows[:t],
        "at": rows[t : t + 1] if t >= 0 else [],
        "next4": rows[t + 1 : t + 5] if t >= 0 else [],
        "later": rows[t + 1 :] if t >= 0 else [],
        "after": rows[t:] if t >= 0 else [],
    }
    for tag, part in windows.items():
        out[tag] = a.q.a.summary(part, tuple(routes)) if part else None
    out.update(
        detail=detail,
        gain=[g for g, _ in control],
        kind=kind,
        interrupt=interrupt,
        corrupt=any(flips),
        damage=a.classify(flips),
        pivot=t,
        actions=actions,
        error=error,
        revised=revised,
    )
    out["cause"] = a.evaluate([v[1] for v in control][1:], pattern[4:23])
    out["_pending"] = a.pending(p, ar, seq)
    return out


def study(seeds):
    return a.model.study(
        seeds, train=train, run=run, paths_fn=lambda: PATHS, cls=State, execute=forward
    )


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
