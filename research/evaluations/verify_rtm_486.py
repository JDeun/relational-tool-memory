"""Independent scalar replay and deliberate corruptions of the 486 evaluation logs.
Run with a standard-library Python from the repository root.
"""

import hashlib
import itertools
import json
import lzma
import math
from collections import Counter, defaultdict
from pathlib import Path


def identity_check():
    from fractions import Fraction as F
    from itertools import product

    def tot(m):
        return sum(m, F(0))

    def scaled(q, l):
        return [u * v for u, v in zip(q, l, strict=True)]

    def normalize(m):
        return [v / tot(m) for v in m]

    def mix(u, v, a):
        return [(1 - a) * x + a * y for x, y in zip(u, v, strict=True)]

    def reduce(m, idx):
        return [
            tot(m[i] for i in range(len(m)) if idx[i] == k) for k in sorted(set(idx))
        ]

    def dist(u, v):
        return tot(abs(a - b) for a, b in zip(u, v, strict=True)) / 2

    si = list(product(range(2), range(2), range(2)))
    g, h, x = map(list, zip(*si))
    checked = 0
    for q0 in (
        (1, 2, 0, 4, 5, 0, 7, 8),
        (0, 0, 1, 0, 0, 2, 0, 0),
        (1, 1, 1, 1, 1, 1, 1, 1),
    ):
        q = normalize(q0)
        for n, p in product(((1, 0), (0, 1), (1, 1), (2, 3)), repeat=2):
            ln, lp = ([F(r[y]) for y in x] for r in (n, p))
            u, v = scaled(q, ln), scaled(q, lp)
            zn, zp = tot(u), tot(v)
            assert zn > 0 and zp > 0
            N, P = normalize(u), normalize(v)
            d = dist(N, P)
            assert d == dist(reduce(N, x), reduce(P, x))
            for a in (F(0), F(1, 5), F(1, 2), F(1), d):
                joint = mix(N, P, a)
                eff = mix([b / zn for b in ln], [b / zp for b in lp], a)
                direct = scaled(q, eff)
                assert tot(direct) == 1 and joint == direct
                for index in (g, h, x):
                    assert reduce(direct, index) == mix(
                        reduce(N, index), reduce(P, index), a
                    )
                checked += 1
    print("exact identity checks", checked)


# Standard-library scalar replay. A source index is sign, wire, bit in this order.


BARS = ([1, 0, 2, 3, 4, 7, 8, 5, 6, 9], [2, 1, 0, 3, 7, 5, 9, 4, 8, 6])
ACT = [k for k in range(10) if k != 3]
LABEL = ACT + [BARS[0][k] for k in ACT] + list(range(10))
I = range(40)


def dot(p, q):
    return sum(a * b for a, b in zip(p, q, strict=True))


def rank(p):
    assert len(p) == 4 and min(p) > -1.0e-10 and abs(sum(p) - 1.0) < 1.0e-10
    return next(i for i, v in enumerate(p) if v >= max(p) - 1.0e-12)


def eq(a, b):
    assert len(a) == len(b) and max(abs(x - y) for x, y in zip(a, b)) < 1.0e-10


def total(x):
    return [sum(x[2 * k + b] for b in (0, 1, 20, 21)) for k in range(10)]


def flat(x):
    return [v for sign in x for pair in sign for v in pair]


def norm(x):
    z = sum(x)
    assert z > 0
    return [v / z for v in x]


def split(i):
    return i // 20, (i // 2) % 10, i % 2


def edge(k, cond, u, v):
    keep, move, share = (0.0, 0.0, 0.0)
    if k != 3:
        j = ACT.index(k)
        keep = cond[j] * (1.0 - u)
        move = cond[j] * u
        share = cond[j + 9] * v
    high = (1.0 - move - share, move + 0.5 * share, 0.5 * share, 0.0)
    low = (0.9, 0.05, 0.0, 0.05)
    dest = k, BARS[0][k], BARS[1][BARS[0][k]], BARS[1][k]
    return dest, high, low, keep, move


def start486(z, i, obs=None, prior=None, key="initial"):
    weights, init = z[key]
    w = weights[i]
    assert len(w) == 6 and abs(sum(w) - 1.0) < 1.0e-10
    x = [0.0] * 40
    by = [0.0] * 28
    for q, layer in zip(w, init[i], strict=True):
        for s, stages in enumerate(layer):
            for j, v in enumerate(stages):
                for b, t in enumerate(v):
                    if obs is not None:
                        t *= obs[20 * s + 2 * LABEL[j] + b]
                    x[20 * s + 2 * LABEL[j] + b] += q * t
                    by[j] += q * t
    den = total(x)
    if obs is None:
        assert abs(sum(x) - 1.0) < 1.0e-10
    reset = [
        v / den[k] if den[k] else 1.0 / LABEL.count(k)
        for k, v in zip(LABEL, by, strict=True)
    ]
    ab = reset[:9] + [reset[9 + ACT.index(BARS[0][k])] for k in ACT]
    if obs is not None:
        ab = [v if den[ACT[j % 9]] else prior[j] for j, v in enumerate(ab)]
    return x, ab


def measure(x, tab):
    return [dot(x, col) for col in zip(*tab)]


def tv(a, b):
    return sum(abs(x - y) for x, y in zip(a, b, strict=True)) / 2


def reduce486(x, ab, reset, rate, g):
    u, v, r = rate
    before, high, left, mid = ([0.0] * 40 for _ in range(4))
    for i, amt in enumerate(x):
        s, k, b = split(i)
        targets, h, d, keep, move = edge(k, ab, u, v)
        for bit, m in [(b, (1 - r) * amt), (1 - b, r * amt)]:
            base = 20 * s + bit
            for j, wire in enumerate(targets):
                dest = base + 2 * wire
                a, b0 = g * h[j] * m, (1 - g) * d[j] * m
                high[dest] += a
                before[dest] += a + b0
                if wire != 3:
                    loc = ACT.index(wire)
                    left[dest] += b0 * reset[loc]
                    mid[dest] += b0 * reset[loc + 9]
            if k != 3:
                left[base + 2 * k] += g * m * keep
                mid[base + 2 * k] += g * m * (1 - v) * ab[9 + ACT.index(k)]
                mid[base + 2 * targets[1]] += g * m * move
    eq([sum(before), sum(high)], [1.0, g])
    return before, high, left, mid


def update486(terms, reset, obs):
    before, high, left, mid = terms
    den = total([b * e for b, e in zip(before, obs)])
    ab = []
    for w in (left, mid):
        vals = total([c * e for c, e in zip(w, obs)])
        for k in ACT:
            ab.append(vals[k] / den[k] if den[k] else reset[len(ab)])
    g = 0.05 + 0.9 * dot(high, obs) / dot(before, obs)
    return ab, g


def margin(p):
    a, b, *_ = sorted(p, reverse=True)
    return a - b


def features(r, p, n, tab):
    u, v = measure(p, tab), measure(n, tab)
    return [
        1.0,
        2 * r - 1.0,
        2 * tv(p, n) - 1.0,
        2 * dot(v, v) - 1.0,
        margin(u) - margin(v),
    ]


def alpha486(f, z, key):
    if key == "V":
        return 1.0
    if key == "N":
        return 0.0
    if key == "threshold":
        return float(f[1] < 0)
    skip = {"constant": (1, 2, 3, 4), "no_past": (1,), "no_delta": (2, 4)}.get(key, ())
    w = z["fitted"][
        key if key in ("constant", "no_past", "no_delta", "blend") else "live"
    ][0]
    return 1.0 / (
        1
        + math.exp(
            (2 if key == "inverse" else -2)
            * dot(w, [0.0 if i in skip else a for i, a in enumerate(f)])
        )
    )


def rates486(before, x, sign, coef):
    prev, cur = total(before), total(x)
    info = [1.0, dot(cur, cur), 2 * tv(prev, cur), sign[0] * sign[1]]
    return [
        1.0 / (1.0 + math.exp(-math.log(p / (1 - p)) - dot(info, c)))
        for p, c in zip((0.06, 0.09, 0.42), zip(*coef), strict=True)
    ]


def walk486(z, i, key):
    mode = "corrected" if key == "repair" else "initial"
    at = z["checks"][i][0]
    x, reset = start486(z, i, key=mode)
    r = z[mode][0][i][0]
    g = 0.5
    params = None
    for t, (sign, mask, read, seen, plain) in enumerate(z["sequence"]):
        obs, basic = flat(seen[i]), flat(plain[i])
        if t != at:
            eq(obs, basic)
        tab = [
            read[i][2 * k + (b ^ (s * int(mask[i][k])))] for s, k, b in map(split, I)
        ]
        log = [0.0] * 8
        if t == 0:
            before = x
            _, ab = start486(z, i, obs, reset, mode)
        else:
            terms = reduce486(x, ab, reset, params, g)
            before = terms[0]
            if t == at:
                zp, zn = dot(before, obs), dot(before, basic)
                p = [a * b / zp for a, b in zip(before, obs)]
                n = [a * b / zn for a, b in zip(before, basic)]
                f = features(r, p, n, tab)
                alpha = alpha486(f, z, key)
                log = f + [alpha, zp, zn]
                obs = [
                    alpha * a / zp + (1 - alpha) * b / zn for a, b in zip(obs, basic)
                ]
                eq([dot(before, obs)], [1.0])
            ab, g = update486(terms, reset, obs)
        x = norm([a * b for a, b in zip(before, obs)])
        params = rates486(before, x, sign[i], z["coef"])
        eq(measure(x, tab), z["predictions"][key][i][t])
        if key in ("live", "repair"):
            trace = "repair_trace" if key == "repair" else "trace"
            eq(x + ab + params + [g] + log, z[trace][i][t])
    return alpha


def mix(a, b, w):
    return [w * x + (1 - w) * y for x, y in zip(a, b, strict=True)]


def feasibility(p, n, y):
    # Maximize the smallest target-minus-rival margin over the unit interval.
    aff = [
        (n[y] - v, p[y] - u - n[y] + v) for j, (u, v) in enumerate(zip(p, n)) if j != y
    ]
    knots = [0.0, 1.0]
    for a, b in aff:
        for c, d in aff:
            if b != d:
                t = (c - a) / (b - d)
                if 0 < t < 1:
                    knots.append(t)
    best = max(min(a + b * t for a, b in aff) for t in knots)
    return (
        "strict" if best > 1.0e-10 else "impossible" if best < -1.0e-10 else "uncertain"
    )


def responses486(z):
    # Hindsight diagnostic on the two OUTPUT sequences, independent of internal blending.
    pred = z["predictions"]
    cells = []
    for i, (at, *_) in enumerate(z["checks"]):
        u, v = 0.0, 0.0
        for t in range(at, 20):
            p, n = [pred[k][i][t] for k in ("V", "N")]
            d = [a - b for a, b in zip(p, n)]
            y = z["gold"][i][t]
            u += d[y] - dot(n, d)
            v += dot(d, d)
        cells.append((u, v))

    def best(u, v):
        return max(0.0, min(1.0, u / v)) if v > 1.0e-16 else 1.0

    def gain(u, v, a):
        return (1 - a * a) * v - 2 * (1 - a) * u

    n = sum(20 - t[0] for t in z["checks"])
    u, v = map(sum, zip(*cells))
    a = best(u, v)
    opt = [best(*c) for c in cells]
    imp = sum(gain(*row, b) for b, row in zip(opt, cells)) / n
    eq([gain(u, v, 0.0)], [sum(gain(*row, 0.0) for row in cells)])
    assert imp >= gain(u, v, a) / n - 1e-10 and gain(u, v, a) >= -1.0e-10
    return {
        "common": a,
        "brier_gain": gain(u, v, a) / n,
        "oracle_gain": imp,
        "prefer_N": sum(x < 1.0e-10 for x in opt),
        "interior": sum(1.0e-10 <= x < 1 - 1.0e-10 for x in opt),
        "prefer_P": sum(x >= 1.0 - 1.0e-10 for x in opt),
    }


def walkB(z, i, key):
    mode = "corrected" if key == "repair" else "initial"
    at = z["checks"][i][0]
    x, reset = start486(z, i, key=mode)
    r = z[mode][0][i][0]
    g = 0.5
    params = None
    chosen = -1
    for t, (sign, mask, read, seen, plain) in enumerate(z["sequence"]):
        obs, basic = flat(seen[i]), flat(plain[i])
        if t != at:
            eq(obs, basic)
        tab = [
            read[i][2 * k + (b ^ (s * int(mask[i][k])))] for s, k, b in map(split, I)
        ]
        log = [0.0] * 9
        if t == 0:
            before = x
            _, ab = start486(z, i, obs, reset, mode)
        else:
            terms = reduce486(x, ab, reset, params, g if t <= at else chosen)
            before = terms[0]
            ab, g = update486(terms, reset, obs)
            if t > at:
                g = chosen
                if not chosen:
                    ab = [0.0] * 18
        x = norm([a * b for a, b in zip(before, obs)])
        params = rates486(before, x, sign[i], z["coef"])
        p = measure(x, tab)
        if t == at:
            n = norm([a * b for a, b in zip(before, basic)])
            q = measure(n, tab)
            j, k, *_ = sorted(range(4), key=lambda m: -q[m])
            d = (p[j] - q[j]) - (p[k] - q[k])
            f = features(r, x, n, tab) + [2 * g - 1, d, (2 * r - 1) * d]
            skip = {"no_past": (1, 7), "no_delta": (2, 4, 6, 7), "additive": (7,)}.get(
                key, ()
            )
            w = z["fitted"][key if skip else "live"][0]
            prob = 1.0 / (
                1
                + math.exp(
                    -2 * dot(w, [0.0 if j in skip else a for j, a in enumerate(f)])
                )
            )
            chosen = int(
                {"long": True, "short": False, "inverse": prob < 0.5}.get(
                    key, prob >= 0.5
                )
            )
            log = f + [prob]
        eq(p, z["predictions"][key][i][t])
        if key in ("live", "repair"):
            trace = "repair_trace" if key == "repair" else "trace"
            eq(x + ab + params + [g] + log + [chosen], z[trace][i][t])
    return chosen


RB = ("live", "repair", "long", "short", "additive", "no_past", "no_delta", "inverse")


def checkB(z, i, c):
    pred = z["predictions"]
    at = z["checks"][i][0]
    take, repair, *rest = [walkB(z, i, key) for key in RB]
    for key in ("V", "N", "threshold", "blend"):
        walk486(z, i, key)
    c["long"] += take
    c["short"] += 1 - take
    c["revised"] += take != repair
    c["interaction"] += take != rest[2]
    c["removed_r"] += take != rest[3]
    c["removed_d"] += take != rest[4]
    c["long_steps"] += take * (19 - at)
    c["short_steps"] += (1 - take) * (19 - at)
    for t, y in enumerate(z["gold"][i]):
        a = pred["live"][i][t]
        p, q = pred["long"][i][t], pred["short"][i][t]
        v = pred["V"][i][t]
        eq(p if take else q, a)
        eq(q if take else p, pred["inverse"][i][t])
        if t <= at:
            eq(a, v)
            eq(p, q)
        else:
            c["future_diff"] += tv(a, v) > 1.0e-6
            c["future_choice"] += rank(a) != rank(v)
            c["disagree"] += rank(p) != rank(q)
            if tv(pred["V"][i][at], pred["N"][i][at]) > 1.0e-6 and rank(a) != rank(v):
                c["outside_scalar"] += 1
                c["nonmix_fix"] += rank(a) == y
                c["nonmix_lost"] += rank(v) == y


def ceiling486(rows, strategies, controls):
    # Separate upper bounds. Each choice is fixed for all 20 reads of one history.
    def score(y, p):
        k, b = p
        return (int(k // 2 == y // 2), int(k % 2 == y % 2), int(k == y), -b)

    perf = []
    for i in range(64):
        sample = rows[i * 20 : i * 20 + 20]
        by = {
            k: [sum(v) for v in zip(*(score(y, p[k]) for _, _, y, p in sample))]
            for k in (*strategies, *controls)
        }
        by["oracle"] = [max(by[k][j] for k in strategies) for j in range(4)]
        perf.append(by)

    def sumrows(k, skip):
        return [
            sum(p[k][j] for i, p in enumerate(perf) if i // 8 != skip) for j in range(4)
        ]

    def bounds(skip):
        oracle = sumrows("oracle", skip)
        best = [max(v) for v in zip(*(sumrows(k, skip) for k in controls))]
        return [a - b for a, b in zip(oracle, best)]

    return {
        "joint": sumrows("oracle", -1),
        "delta": bounds(-1),
        "omit": [min(v) for v in zip(*(bounds(k) for k in range(8)))],
    }


ROLES = (
    "live",
    "repair",
    "V",
    "N",
    "threshold",
    "inverse",
    "constant",
    "no_past",
    "no_delta",
)


def checkA(z, i, c):
    pred = z["predictions"]
    at = z["checks"][i][0]
    alpha, repair, *_ = [walk486(z, i, role) for role in ROLES]
    c["alpha"] += alpha / 64
    c["repair_shift"] += abs(repair - alpha) / 64
    c["max_alpha"] = max(c["max_alpha"], alpha)
    c["min_alpha"] = min(c.get("min_alpha", 1.0), alpha)
    for t, y in enumerate(z["gold"][i]):
        p, q = pred["V"][i][t], pred["N"][i][t]
        a = pred["live"][i][t]
        blend = mix(p, q, alpha)
        eq(blend, pred["pair"][i][t])
        eq(blend if t == at else p, pred["answer"][i][t])
        if t == at:
            eq(blend, a)
            c["moved"] += tv(p, q) > 1.0e-6
            if rank(p) != y:
                c[feasibility(p, q, y)] += 1
                c["wrong"] += 1
                c["fix"] += rank(a) == y
                c["N_fix"] += rank(q) == y
            c["lost"] += rank(a) != y == rank(p)
        if t > at:
            c["future_diff"] += tv(a, blend) > 1.0e-6
            c["future_choice"] += rank(a) != rank(blend)
    c["naive_extra_steps"] += 19 - at
    c["two_updates"] += 20 - at
    c["two_final_states"] += 2


def summary486(z):
    if "database" in z:
        return summarizeSQL(z)
    pred = z["predictions"]
    assert z["n"] == 8 and len(z["gold"]) == 64 and len(z["sequence"]) == 20
    assert max(z["errors"]) < 1.0e-10
    for _, (curve, grad, fd) in z["fitted"].values():
        assert len(curve) == 24 and abs(grad - fd) < 1.0e-6
    rows = []
    c = Counter()
    for i, (at, *_) in enumerate(z["checks"]):
        assert (
            2 <= at <= 16
            and len(z["checks"]) == len(z["trace"]) == len(z["damage"]) == 64
        )
        assert len(z["trace"][i]) == len(z["repair_trace"][i]) == 20
        assert all(len(q) == 64 and len(q[i]) == 20 for q in pred.values())
        assert len(z["gold"][i]) == 20 and all(y in range(4) for y in z["gold"][i])
        if "long" in pred:
            checkB(z, i, c)
        else:
            checkA(z, i, c)
        for t, y in enumerate(z["gold"][i]):
            p = {k: v[i][t] for k, v in pred.items()}
            for k in ("matched", "expanded"):
                eq(p["live"], p[k])
                assert rank(p["live"]) == rank(p[k])
            rows.append(
                (
                    i // 8,
                    t - at,
                    y,
                    {
                        k: (rank(v), sum((a - (j == y)) ** 2 for j, a in enumerate(v)))
                        for k, v in p.items()
                    },
                )
            )
    assert len(rows) == 1280

    def totals(sel, key):
        counts = [0, 0, 0]
        fixed = lost = 0
        cost = 0.0
        for wire, t, y, p in sel:
            j, b = p[key]
            v = p["live"][0]
            cost += b
            counts[0] += j // 2 == y // 2
            counts[1] += j % 2 == y % 2
            counts[2] += j == y
            fixed += v == y != j
            lost += v != y == j
        return [*counts, cost / len(sel), fixed, lost]

    def score(sel):
        return {k: totals(sel, k) for k in pred}

    all_scores = score(rows)
    ex = [score([r for r in rows if r[0] != j]) for j in range(8)]
    omit = {
        k: [min(v["live"][j] - v[k][j] for v in ex) for j in range(3)] for k in pred
    }
    events = [r for r in rows if r[1] >= 0]
    now = score([r for r in events if r[1] == 0])
    later = [r for r in events if r[1] > 0]
    late = score(later)
    post = score(events)
    for v in (all_scores, post, late, now):
        for k, s in v.items():
            assert v["live"][2] - s[2] == s[4] - s[5]
    selection = [k for k in pred if k not in ("repair", "expanded", "live")]
    passed = all(
        min(omit[k]) > 0
        and all(all_scores["live"][j] > all_scores[k][j] for j in range(3))
        and all_scores["live"][3] < all_scores[k][3]
        for k in selection
    )

    def better(scope, controls):
        return all(
            scope["live"][2] > scope[k][2] and scope["live"][3] < scope[k][3]
            for k in controls
        )

    expected = better(post, ("V", "no_delta", "no_past", "constant"))
    upper = None
    if "long" in pred:
        expected = bool(
            c["long"]
            and c["short"]
            and better(late, ("V", "long", "short", "additive", "no_past", "no_delta"))
        )
        upper = ceiling486(
            rows,
            ("long", "short"),
            ("V", "adjust", "direct", "phase112", "stage_full", "adapter", "output"),
        )
    evidence = {}
    for k, pick in (
        ("damaged", lambda j: z["damage"][j] > 0),
        ("intact", lambda j: not z["damage"][j]),
        ("trusted", lambda j: z["initial"][0][j][0] >= 0.5),
        ("unlikely", lambda j: z["initial"][0][j][0] < 0.5),
    ):
        subset = [r for j, r in enumerate(rows) if pick(j // 20) and r[1] >= 0]
        if subset:
            evidence[k] = [
                len(subset),
                *[totals(subset, q)[2] for q in ("live", "V", "N", "repair", "adjust")],
            ]
    wires = {
        k: [
            sum(
                int(r[3]["live"][0] == r[2]) - int(r[3][k][0] == r[2])
                for r in rows
                if r[0] == j
            )
            for j in range(8)
        ]
        for k in selection
    }
    return {
        "output_oracle": responses486(z),
        "upper": upper,
        "first": z["first"],
        "diag": dict(c),
        "n": len(events),
        "total": all_scores,
        "post": post,
        "now": now,
        "late": late,
        "subgroups": evidence,
        "omit": omit,
        "wire": wires,
        "passed": passed,
        "expected": expected,
        "error": max(z["errors"]),
    }


def mutate486(z):
    if "database" in z:
        return mutateSQL(z)

    def challenge(row, j, key):
        orig = row[j]
        try:
            row[j] = orig + 0.01
            (walkB if "long" in z["predictions"] else walk486)(z, 0, key)
        except AssertionError:
            return 1
        finally:
            row[j] = orig
        raise AssertionError((key, j))

    total = 0
    t = z["checks"][0][0]
    for key, name in (("live", "trace"), ("repair", "repair_trace")):
        for at in (0, t, t + 1, 19):
            row = z[name][0][at]
            for j in range(len(row)):
                total += challenge(row, j, key)
    for k in RB if "long" in z["predictions"] else ROLES:
        total += challenge(z["predictions"][k][0][t + 1], 0, k)
    return total


def norm3(x):
    assert min(x) >= 0.0
    return norm(x)


def smax(x):
    return norm([math.exp(a - max(x)) for a in x])


def prob3(x, p, y):
    return norm3([v if (i == p) == bool(y) else 0.0 for i, v in enumerate(x)])


def h486():
    for axis in (0, 1):
        for perm in itertools.permutations(range(3)):
            yield tuple(perm[divmod(i, 3)[axis]] for i in range(9))


H = list(h486())


def exact486(keys, v, q, is_clean):
    posterior = [0.0] * 3
    for j, h in enumerate(H):
        axis = 0.25 if j < 6 else 0.75
        for i in range(-1, 9):
            for d in [0] if i == -1 else [1, 2]:
                hypoth = [(val + d * (k == i)) % 3 for k, val in enumerate(h)]
                if sum(hypoth[k] != c for k, c in zip(keys, v, strict=True)) == int(
                    not is_clean
                ):
                    posterior[hypoth[q]] += axis * (18.0 if i == -1 else 1.0)
    return norm(posterior)


def rough486(keys, v, q):
    scores = [0.0] * 3
    for h in H:
        scores[h[q]] += 8.0 ** sum(h[k] == c for k, c in zip(keys, v))
    return norm(scores)


def replaySQL(z, i):
    keys, v, q, p, y = z["public"][i]
    j, true = z["patch"][i]
    gold, identity, exception = z["private"][i]
    corrected = v.copy()
    corrected[j] = true
    assert len(keys) == len(v) == 8 and q not in keys and v[j] != true
    assert set(keys + [q]) <= set(range(9)) and set(v + [gold, true]) <= set(range(3))
    h = H[identity]
    changed = set()
    for loc, u in zip(keys + [q], corrected + [gold]):
        if u != h[loc]:
            changed.add(loc)
        if loc == exception:
            assert u != h[loc]
    assert changed <= {exception}
    for k in set(keys):
        assert len({a for b, a in zip(keys, corrected) if b == k}) == 1
    public = rough486(keys, v, q)
    # Use the same floating representation as the chooser if the information gain ties.
    assert p in (1, 2) and y == int(p == gold)
    assert public[p] * (1.0 - public[p]) + 1.0e-12 >= public[3 - p] * (
        1.0 - public[3 - p]
    )
    ref, actions = z["database"][i]
    assert len(actions) == 3 and actions[gold] == ref
    for act, path in enumerate(actions):
        assert len(path) == 2
        base = {"Map": 1, "Oak": 2, "unrelated": 99}
        for task, (a, b, num) in enumerate(
            (("Map", "map", 11), ("Oak", "Oak ", 22)), 1
        ):
            if act == task and gold == task:
                base[a] = num
            elif act != task and gold != task:
                base[b] = num
            assert path[task - 1] == [list(row) for row in sorted(base.items())]
        assert (path == ref) == (act == gold)
    params = z["parameters"]

    def linear(name, x):
        return [
            dot(row, x) + bias
            for row, bias in zip(
                params[name + ".weight"],
                params.get(name + ".bias", [0.0] * 8),
                strict=True,
            )
        ]

    def kernel(k):
        a, b = divmod(k, 3)
        f = [int(j == a or j == 3 + b) for j in range(6)]
        v = linear("key", f)
        l = math.sqrt(dot(v, v))
        x, y = [1.0 / (1.0 + math.exp(-w)) for w in linear("gate", f)]
        return [w / l for w in v], 0.9 + 0.1 * x, y

    def read(mem):
        return smax(linear("out", [dot(v, kernel(q)[0]) for v in mem]))

    def zeros():
        return [[0.0] * 8 for _ in range(8)]

    def write(labels):
        m = zeros()
        for loc, token in zip(keys, labels):
            k, a, b = kernel(loc)
            for r, t in enumerate(params["val.weight"][token]):
                delta = b * (t - a * dot(m[r], k))
                m[r] = [a * c + delta * u for c, u in zip(m[r], k)]
        return m

    m0, m1 = write(v), write(corrected)
    k, _, b = kernel(keys[j])
    difference = [
        u - w for u, w in zip(params["val.weight"][true], params["val.weight"][v[j]])
    ]
    vec = [u * b for u in k]

    def apply(m, w):
        return [[a + c * d for a, d in zip(row, w)] for row, c in zip(m, difference)]

    naive = apply(m0, vec)
    for loc in keys[j + 1 :]:
        k, a, b = kernel(loc)
        proj = dot(k, vec)
        vec = [a * (u - b * t * proj) for u, t in zip(vec, k)]
    fixed = apply(m0, vec)
    naive_error = max(abs(x - y) for v, w in zip(m1, naive) for x, y in zip(v, w))
    eq([naive_error], [z["errors"]["naive"][i]])
    for row, val in zip(fixed, m1):
        eq(row, val)
    for step, (mem, labels) in enumerate(((m0, v), (m1, corrected))):
        pred = z["outputs"][step]
        order = max(
            range(8),
            key=lambda u: ((keys[u] // 3 == q // 3) + (keys[u] % 3 == q % 3), u),
        )
        latest = [0.85 if y == labels[order] else 0.075 for y in range(3)]
        formulas = {
            "memory": read(mem),
            "replay": read(mem),
            "direct": read(mem),
            "naive": read(naive if step else m0),
            "removed": read(zeros()),
            "inverted": read([[-x for x in row] for row in mem]),
            "nearest": latest,
            "rules": rough486(keys, labels, q),
            "enumerate": exact486(keys, labels, q, step),
        }
        eq(read(mem), pred["unverified"][i])
        for name, raw in formulas.items():
            eq(prob3(raw, p, y), pred[name][i])


def summarizeSQL(z):
    assert z["n"] == 8 and len(z["curve"]) == 48 and len(z["public"]) == 192
    assert all(
        len(e) == 192 and max(e) < 1.0e-10
        for k, e in z["errors"].items()
        if k != "naive"
    )
    counts = defaultdict(Counter)
    breaks = Counter()
    for i in range(192):
        replaySQL(z, i)
        j, _truth = z["patch"][i]
        gold, ident, exc = z["private"][i]
        _keys, _v, q, _p, y = z["public"][i]
        breaks["yes"] += y
        breaks["active"] += exc == q
        breaks["exception"] += exc >= 0
        breaks["axis0"] += ident < 6
        breaks["naive_error"] += z["errors"]["naive"][i] > 1.0e-10
        breaks["nonfinal"] += j < 7
        ref, trajectories = z["database"][i]
        for method in z["outputs"][0]:
            pp = [row[method][i] for row in z["outputs"]]
            ans = [max(range(3), key=v.__getitem__) for v in pp]
            ok = [trajectories[k] == ref for k in ans]
            c = counts[method]
            c["first_step"] += trajectories[ans[0]][0] == ref[0]
            c["dirty"] += ok[0]
            c["clean"] += ok[1]
            c["both"] += all(ok)
            c["fix"] += ok[1] and not ok[0]
            c["lost"] += ok[0] and not ok[1]
            c["both_no"] += not y and all(ok)
            c["both_exception"] += exc == q and all(ok)
            c["brier"] += (
                sum((a - (k == gold)) ** 2 for v in pp for k, a in enumerate(v)) / 384
            )
            c["wire" + str(i // 24)] += all(ok)
            c["changed"] += ans[0] != ans[1]
            if method == "naive":
                breaks["naive_answers"] += ans[1] != max(
                    range(3), key=z["outputs"][1]["memory"][i].__getitem__
                )
    for c in counts.values():
        assert c["fix"] - c["lost"] == c["clean"] - c["dirty"]
    return {
        "first": z["first"],
        "stats": dict(breaks),
        "scores": {k: dict(c) for k, c in counts.items()},
        "max_error": max(max(p) for k, p in z["errors"].items() if k != "naive"),
        "max_naive": max(z["errors"]["naive"]),
        "expected": all(
            counts["memory"]["both"] > counts[k]["both"] for k in ("removed", "nearest")
        ),
        "sqlite": z["sqlite"],
        "loss": [z["curve"][0], z["curve"][-1]],
    }


def mutateSQL(z):
    n = 0
    for i in (0, 191):
        fields = [(r[k][i], j) for r in z["outputs"] for k in r for j in range(3)]
        fields.extend(
            [
                (z["database"][i][0][0][0], 1),
                (z["errors"]["naive"], i),
                (z["public"][i], 4),
            ]
        )
        for a, b in fields:
            old = a[b]
            try:
                a[b] = old + 0.01
                replaySQL(z, i)
            except AssertionError:
                n += 1
            else:
                raise AssertionError("unchecked SQL field")
            finally:
                a[b] = old
    return n


def main():
    identity_check()
    paths = [
        "research/results/rtm-dory2-glassmeadowkestrel-5b1c26e97/glassmeadowkestrel.json.xz",
        "research/results/rtm-dory2-bluemireteal-5b1c26e97/bluemireteal.json.xz",
        "research/results/rtm-dory2-opalcreektern-e4d5dfc44/opalcreektern.json.xz",
        "research/results/rtm-dory2-willowbrookwagtail-e4d5dfc44/willowbrookwagtail.json.xz",
        "research/results/rtm-sqlite-sqlitedelta-9a5127716/sqlitedelta.json.xz",
        "research/results/rtm-sqlite-sqlitedeltarepeat-9a5127716/sqlitedeltarepeat.json.xz",
    ]
    expected = [
        "384c9d43c5151110279e7c42ddc18785a4308993a5f3670758d5b764b87c3021",
        "ce6f0c496489136f5eef30578164f67cacd82c958d58a16f927979f5f1b8843d",
        "c68037916d5d36b7e7c4f952c88003db552833a300a02717fa22d5bc70b69780",
        "f1c2c53957c520cf5c88e088fa933f9f33bf896595cb1553c5d4d16a01065c2b",
        "49c7e09ce3bbd836025d30459fc75aeb24a58bcb9567689887566a9346372ca1",
        "4f1ab96481487e6cebc46988d7bb278da1afec3fcef60767022ce744fb582ee1",
    ]
    mutations = [569, 569, 584, 584, 126, 126]
    digests = [
        "e062a335d2384eb3729d2825709516b7a3752e3d7813332a4465225ed4d830e0",
        "40f70891e6b3172e438a190ef1640747f2a2d922e5ab9d760c641457b9047538",
        "2d5ab0f80cda339c356109b067865e8718656d896018fe22c4acaefff542eb8e",
        "b11352078cc4ae0e7a831132806c1b49ef8865754ba3794ee8b5a122e718835d",
        "404bbdaa4bce205f565176045b5d76298055d2ddc351336745a42a2bc0156489",
        "8b246c468c457d8cf94ab9b9af758936a99f28eef2af12ea9f3a62d5e56914a4",
    ]
    rows = []
    for p, w, n, expected_report in zip(
        paths, expected, mutations, digests, strict=True
    ):
        compressed = Path(p).read_bytes()
        assert hashlib.sha256(compressed).hexdigest() == w
        z = json.loads(lzma.decompress(compressed))
        report = summary486(z)
        report["mutations"] = mutate486(z)
        assert report["mutations"] == n
        rows.append(report)
        digest = hashlib.sha256(
            json.dumps(report, sort_keys=True, allow_nan=False).encode()
        ).hexdigest()
        assert digest == expected_report
        print(
            report["first"],
            digest,
            report["scores"]["memory"]
            if "scores" in report
            else report["total"]["live"],
            report["expected"],
            report.get("passed", False),
        )
    print("verified 486", sum(mutations), "perturbations")

    bench = json.loads(Path("research/results/rtm-sqlite-486-cpu.json").read_text())
    assert bench["commit"] == "8acd7e57af978c134e3599e329971ed26975c57b"
    assert len(bench["pairs"]) == 3
    for pair in bench["pairs"]:
        assert len(pair) == 2 and abs(pair[0]["check"] - pair[1]["check"]) < 1.0e-8
        assert {v["mode"] for v in pair} == {"rank", "replay"}
        for rec in pair:
            assert rec["peak"] >= rec["base"] and rec["resident"] == 8159232
            ns = sorted(rec["ns"])
            assert len(ns) == 9 and min(ns) > 0
            print(
                rec["mode"],
                ns[4] / 1.0e6,
                ns[-1] / 1.0e6,
                rec["peak"] / 2**20,
                (rec["peak"] - rec["base"]) / 2**20,
            )


if __name__ == "__main__":
    main()
