"""CROAKER. Receding-horizon decisions using only purchased evidence."""

import json
from bisect import bisect_right
from fractions import Fraction as Q
from functools import cache
from random import Random

ORDERS = {"++": (1, 1), "+-": (1, -1), "-+": (-1, 1), "--": (-1, -1)}
N = 64
STREAMS = 64
WINDOWS = {"early": (0, 32), "next8": (32, 40), "rest": (40, N), "all": (0, N)}
POLICIES = ("old", "both", "greedy", "future8", "static8")
COST16 = 3
SCALE = 4096


def transition(m, product, decay):
    """m is the mean world sign. A alone is fair in either world.

    Given the world, E[observed A * observed B] = +/- (7/8)(3/4)^2.
    product=0 means no second purchase. Decay is 16 times (1-2h).
    """
    return Q(decay, 16) * (128 * m + 63 * product) / (128 + 63 * product * m)


def hull(lines):
    """Upper envelope of (slope, intercept) pairs on [-1,1]."""
    best = {}
    for s, b in lines:
        best[s] = max(b, best.get(s, b))
    starts = []
    active = []
    for s, b in sorted(best.items()):
        while active:
            prev, base = active[-1]
            cross = Q(base - b, s - prev)
            if cross > starts[-1]:
                break
            active.pop()
            starts.pop()
        if not active:
            cross = Q(-1)
        if cross < 1:
            starts.append(cross)
            active.append((s, b))
    return tuple(starts), tuple(active)


def add_envelopes(a, b):
    """The optimal receipt branches change only at the union of breakpoints."""
    i = j = 0
    for x in sorted(set(a[0]).union(b[0])):
        if i + 1 < len(a[0]) and a[0][i + 1] == x:
            i += 1
        if j + 1 < len(b[0]) and b[0][j + 1] == x:
            j += 1
        s, u = a[1][i]
        t, v = b[1][j]
        yield s + t, u + v


@cache
def plans(left, decay):
    """Two envelopes, in units of 1 / (64 * SCALE**(left-1)).

    A-only: conditional mean of B is 21/32 * m * observed A.
    A + B: the B receipt is stronger than this prior, so always follow B.
    Immediate net values in 64ths are 20+21|m| and 32 respectively.
    """
    if left < 1 or left > 9 or decay not in (15, 16):
        raise ValueError("unsupported horizon or persistence")
    if left == 1:
        return hull(((-21, 20), (21, 20))), hull(((0, 32),))
    old_skip, old_buy = plans(left - 1, decay)
    prior = hull(old_skip[1] + old_buy[1])[1]
    unit = SCALE ** (left - 1)
    skip = hull(
        (256 * decay * s + sign * 21 * unit, SCALE * b + 20 * unit)
        for s, b in prior
        for sign in (-1, 1)
    )

    def branch(z):
        # Multiply by P(z)=(128+63*z*m)/256 before summing.
        # The Bayes denominator cancels, preserving affine pieces.
        return hull(
            (128 * decay * s + 16 * 63 * z * b, 63 * z * decay * s + 2048 * b)
            for s, b in prior
        )

    buy = hull((s, b + 32 * unit) for s, b in add_envelopes(branch(-1), branch(1)))
    return skip, buy


def compare(m, left, decay):
    # Common, positive denominators cancel even in exact ties.
    for starts, lines in plans(left, decay):
        s, b = lines[bisect_right(starts, m) - 1]
        yield s * m.numerator + b * m.denominator


def request(policy, m, remaining):
    if policy in ("old", "both"):
        return policy == "both"
    left = 1 if policy == "greedy" else min(9, remaining)
    skip, buy = compare(m, left, 16 if policy == "static8" else 15)
    return buy > skip


def respond(policy, m, a, b=None):
    """Interface deliberately excludes truth, world, and unpurchased responses."""
    if policy == "old":
        return a, m
    if policy == "both":
        return b, m
    prediction = b if b is not None else (a if m >= 0 else -a)
    z = 0 if b is None else a * b
    return prediction, transition(m, z, 16 if policy == "static8" else 15)


def draw(rng, world):
    # Sample the four (A,B) pairs ++,--,+-,-+ with the specified masses.
    k = rng.randrange(32)
    h = 15 if world == 1 else 1
    a, b = (
        (1, 1)
        if k < h
        else (-1, -1)
        if k < 2 * h
        else (1, -1)
        if k < h + 16
        else (-1, 1)
    )
    return b, a if rng.randrange(8) else -a, b if rng.randrange(8) else -b


def stream(seed, order):
    rng = Random(seed)
    state = dict.fromkeys(POLICIES, Q())
    rows = {k: [] for k in POLICIES}
    for t in range(N):
        truth, a, latent_b = draw(rng, order[t // 32])
        predictions = {}
        for k in POLICIES:
            # A is already paid for. Its marginal is independent of the world.
            buy = request(k, state[k], N - t)
            guess, state[k] = respond(k, state[k], a, latent_b if buy else None)
            predictions[k] = guess, buy
        baseline = predictions["both"][0] == truth
        for k, (guess, buy) in predictions.items():
            hit = guess == truth
            rows[k].append((hit, buy, hit and not baseline, baseline and not hit))
    return rows


def deletion(deltas, length, scale=1):
    """Delete one independent stream, then average over retained tools."""
    total = sum(deltas)
    den = (len(deltas) - 1) * length * scale
    return {
        "min": str(Q(total - max(deltas), den)),
        "max": str(Q(total - min(deltas), den)),
        "positive": sum(total > d for d in deltas),
        "ties": sum(total == d for d in deltas),
    }


def net16(row, length):
    hits, checks, _, _ = row
    return 16 * hits - COST16 * (length + checks)


def summarize(streams, start, end):
    length = end - start
    n = len(streams) * length
    data = {
        k: [tuple(map(sum, zip(*r[k][start:end], strict=True))) for r in streams]
        for k in POLICIES
    }
    result = {}
    for k, rows in data.items():
        hits, checks, fixed, lost = map(sum, zip(*rows, strict=True))
        delta = [r[0] - b[0] for r, b in zip(rows, data["both"], strict=True)]
        if sum(delta) != fixed - lost:
            raise ArithmeticError("unpaired gain or loss")
        diffs = {}
        for base in ("both", "greedy"):
            ds = [
                net16(r, length) - net16(b, length)
                for r, b in zip(rows, data[base], strict=True)
            ]
            diffs[base] = {
                "net_delta": str(Q(sum(ds), 16 * n)),
                "loo": deletion(ds, length, 16),
            }
        total = 16 * hits - COST16 * (n + checks)
        result[k] = {
            "hits": hits,
            "second": checks,
            "fixed": fixed,
            "lost": lost,
            "net": str(Q(total, 16)),
            "net_per_tool": str(Q(total, 16 * n)),
            "loo_hits_vs_both": deletion(delta, length),
            "vs": diffs,
        }
    return {"tools": n, "policies": result}


def audit():
    seeds = [
        [2204001 + 100 * i + j for j in range(STREAMS)] for i in range(len(ORDERS))
    ]
    distinct = len({s for row in seeds for s in row})
    if distinct != len(ORDERS) * STREAMS:
        raise ArithmeticError("duplicate seed")
    cases = {}
    for (name, order), group in zip(ORDERS.items(), seeds, strict=True):
        rows = [stream(s, order) for s in group]
        cases[name] = {k: summarize(rows, *span) for k, span in WINDOWS.items()}
    return {
        "distinct_seeds": distinct,
        "order": tuple(ORDERS),
        "streams_per_order": STREAMS,
        "windows": WINDOWS,
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, separators=(",", ":")))
