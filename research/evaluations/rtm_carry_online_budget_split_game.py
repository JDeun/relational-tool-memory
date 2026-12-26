"""R4980. Exact minimax directional derivatives and a held-repeat safety test."""

import argparse
import json
from fractions import Fraction as F

import numpy as np
import rtm_carry_online_budget_split_bound as bound

REG = "f9b5c8014e740f9725a4e8967ee22fb9e1a70ae3"
REF = bound.ROOT / "rtm-autoresearch-4979-split-bound.json"
LOCK = "5db57b2939252ae88de4f09f42cfa70808ecbe66d0b3c676e98ecf728fe26f26"
LIMIT = -bound.LIMIT


def game(s):
    # Positive shift reduces the game to max sum(u), (s+shift).T @ u <= 1.
    m, n = len(s), len(s[0])
    assert all(len(row) == n for row in s) and m * n
    shift = 1 + max(abs(x) for row in s for x in row)
    tab = [
        [F(row[j]) + shift for row in s] + [F(j == k) for k in range(n)] + [F(1)]
        for j in range(n)
    ]
    tab.append([F(-1)] * m + [F(0)] * (n + 1))
    basis = list(range(m, m + n))
    # Bland's rule, including ties among leaving variables.
    for step in range(10000):
        enter = next((k for k, x in enumerate(tab[-1][:-1]) if x < 0), None)
        if enter is None:
            break
        _, _, leave = min(
            (r[-1] / r[enter], basis[j], j)
            for j, r in enumerate(tab[:-1])
            if r[enter] > 0
        )
        pivot = tab[leave][enter]
        row = [t / pivot for t in tab[leave]]
        for j, r in enumerate(tab):
            if j != leave and r[enter]:
                tab[j] = [x - r[enter] * y for x, y in zip(r, row, strict=True)]
        tab[leave] = row
        basis[leave] = enter
    else:
        raise ArithmeticError("simplex pivot limit")
    den = tab[-1][-1]
    assert den > 0
    u = [F(0)] * m
    for i, j in enumerate(basis):
        if j < m:
            u[j] = tab[i][-1] / den
    v = [x / den for x in tab[-1][m:-1]]
    assert min(u + v) >= 0 and sum(u) == sum(v) == 1
    lower = [sum(x * y for x, y in zip(r, v, strict=True)) for r in s]
    upper = [
        sum(x * y for x, y in zip(c, u, strict=True)) for c in zip(*s, strict=True)
    ]
    value = 1 / den - shift
    assert min(lower) == value == max(upper)
    return value, u, v, lower, step


def policy(x):
    weights = []
    for a, b, c, d in (x[:4], x[4:]):
        assert min(a, b, c, d, 1 - a - b, 1 - c - d) >= 0
        weights.append([i * j for i in (1 - a - b, a, b) for j in (1 - c - d, c, d)])
    assert all(sum(w) == 1 and min(w) >= 0 for w in weights)
    return weights


def value(g, train, k, w):
    return sum(
        x * y * sum(F(g[n, b, k, i, j]) for n in train)
        for b, z in enumerate(w)
        for i, x in enumerate(z)
        if x
        for j, y in enumerate(z)
        if y
    ) / len(train)


def solve(g, keys, train):
    guard = [k for k, r in enumerate(keys) if not r.endswith("/all")]
    idx = [(b, i) for b in range(2) for i in bound.DIRECTIONS]
    active = [
        j
        for j, (b, i) in enumerate(idx)
        if any(
            g[n, b, k, i, i] != 2 * g[n, b, k, i, 0] for n in train for k in range(24)
        )
    ]
    slopes = [
        [
            2 * sum(F(g[n, b, k, i, 0]) for n in train) / len(train)
            for j, (b, i) in enumerate(idx)
            if j in active
        ]
        for k in guard
    ]
    val, u, v, lower, it = game(slopes)
    direction = [F(0)] * 8
    for j, x in zip(active, v, strict=True):
        direction[j] = x
    t = F(0)
    status = "excluded" if val < -LIMIT else "unresolved"
    if val > LIMIT:
        status = "feasible"
        full = policy(direction)
        # The exact quadratic in t is recovered from the three simple vertices
        # (first, low movement and high movement), without high-order roundoff.
        c = []
        for k, l in zip(guard, lower, strict=True):
            curvature = sum(
                x
                * y
                * sum(
                    F(g[n, b, k, i, 0]) + F(g[n, b, k, j, 0]) - F(g[n, b, k, i, j])
                    for n in train
                )
                for a, (b, i) in enumerate(idx)
                if (x := direction[a])
                for d, (r, j) in enumerate(idx)
                if b == r and (y := direction[d])
            ) / len(train)
            assert curvature >= 0 and abs(l - curvature - value(g, train, k, full)) < F(
                1, 10**14
            )
            c.append(curvature)
        t = min([F(1)] + [l / (2 * cc) for l, cc in zip(lower, c, strict=True) if cc])
        assert t > 0 and all(
            t * l - t * t * cc > 0 for l, cc in zip(lower, c, strict=True)
        )
    w = policy([t * x for x in direction])
    actual = [value(g, train, k, w) for k in guard]
    if t:
        assert min(actual) > 0
    else:
        assert all(x == 0 for x in actual)
    return {
        "train": train,
        "status": status,
        "pivots": it,
        "margin": float(val),
        "exactMargin": str(val),
        "guardWeights": {keys[k]: str(x) for k, x in zip(guard, u, strict=True) if x},
        "direction": {
            key: str(x) for key, x in zip(bound.NAMES, direction, strict=True) if x
        },
        "step": float(t),
        "exactStep": str(t),
        "minTrainGain": float(min(actual)),
    }, w


def scores(g, keys):
    complete, _ = solve(g, keys, list(range(4)))
    folds = []
    for j in range(4):
        data, w = solve(g, keys, [k for k in range(4) if k != j])
        held = np.array([float(value(g, [j], k, w)) for k in range(24)])
        x = np.array(w, float)
        check = np.einsum("bi,bkij,bj->k", x, g[j], x)
        assert abs(check - held).max() < 1e-14
        folds.append({**data, "held": j, "gains": held.tolist()})
    avg = np.mean([r["gains"] for r in folds], 0)
    main = np.array([k.endswith("/all") for k in keys])
    return {
        "pooled": complete,
        "folds": folds,
        "averages": avg.tolist(),
        "gain": float(avg[main].mean()),
        "worstGuard": float(avg[~main].min()),
        "losses": int((avg[~main] < 0).sum()),
        "activeFolds": sum(f["step"] > 0 for f in folds),
        "passes": bool(avg[~main].min() > 0 and avg[main].mean() > 0),
    }


def report():
    assert bound.sha(REF) == LOCK
    ref = json.loads(REF.read_text())
    p = bound.ROOT / "rtm-autoresearch-4978-split-score.json"
    assert bound.sha(p) == ref["score"] == bound.LOCK
    prev = json.loads(p.read_text())
    panels = []
    for i, h in enumerate(ref["inputs"]):
        path = bound.ROOT / f"rtm-autoresearch-{4974 + i}-split-head.npz"
        assert bound.sha(path) == h == prev["inputs"][i]
        with np.load(path) as z:
            assert (
                tuple(z["methods"]) == bound.METHODS and tuple(z["arms"]) == bound.ARMS
            )
            assert (
                z["keys"].tolist() == prev["keys"]
                and tuple(z["groups"]) == bound.GROUPS
            )
            panels.append(z["gains"])
    data = np.array(panels)
    out = {}
    for a, arm in enumerate(bound.ARMS):
        out[arm] = {}
        for j, name in enumerate(bound.METHODS):
            r = scores(data[:, :, :, a, j], prev["keys"])
            earlier = ref["results"][arm][name]["witness"]
            if earlier:
                assert (
                    r["pooled"]["status"] == "excluded"
                    and r["pooled"]["margin"] <= earlier["largestSlope"] + 1e-14
                )
            out[arm][name] = r
    return {
        "run": 4980,
        "registration": REG,
        "source": LOCK,
        "keys": prev["keys"],
        "results": out,
    }


def test():
    for n in (2, 3, 8):
        for sign in (1, -1):
            s = [[F(sign * int(i == j)) for j in range(n)] for i in range(n)]
            val, u, v, _, _ = game(s)
            assert val == F(sign, n) and u == v == [F(1, n)] * n
    assert game([[F(0)] * 2] * 3)[0] == 0
    assert game([[F(1), F(-1)], [F(-1), F(1)], [F(1), F(1)]])[0] == 0
    keys = [f"guard/{j}" for j in range(20)] + [f"{j}/all" for j in range(4)]
    move = np.array([x + y for x in (0, 0.25, 0.125) for y in (0, 0.25, 0.125)])
    g = np.broadcast_to(
        (move[:, None] + move) * 0.1 - np.outer(move, move), (4, 2, 24, 9, 9)
    ).copy()
    r = scores(g, keys)
    assert r["passes"] and r["activeFolds"] == 4 and 0 < r["pooled"]["step"] < 1
    g[2, :, 0] = -np.outer(move, move) - (move[:, None] + move)
    alt = scores(g, keys)
    assert alt["folds"][2]["direction"] == r["folds"][2]["direction"]
    assert alt["folds"][2]["exactStep"] == r["folds"][2]["exactStep"]
    assert alt["folds"][2]["gains"][0] < 0 and alt["pooled"]["status"] == "excluded"
    return True


if __name__ == "__main__":
    p = argparse.ArgumentParser(allow_abbrev=False)
    p.add_argument("--check", action="store_true")
    if not __debug__:
        p.error("Assertions required")
    assert test()
    print(
        json.dumps(
            True if p.parse_args().check else report(),
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
