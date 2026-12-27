"""ESCOLAR. A single least-favourable overlap for safe additional probes.

Let p_ds be P(signal pair=s | drift=d). At fixed marginals e,d and overlap
x, a correction at s gains g_s(x)=(2e+d-1-2x)p_0s + (d-2x)p_1s.
This uses signal independence of semantic error conditional on drift.
Costs depend only on the signal law, so every fixed tree has a nonincreasing
net gain over always keeping the original. All trees share the same worst
endpoint, including any pre-observation mixture: a deterministic maximizer
there cannot be beaten in worst gain. This does not hold for absolute net.

For the entire feasible interval x=maximal=min(e,d). If e<=d and e>=d/2,
the two coefficients are d-1 and d-2e. If e>d they are 2e-d-1 and -d.
Thus the no-call conclusion in the second case also needs 2e<=1+d.
Unconditional claims using e>=d/2 alone are tested, not assumed.
"""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product
from math import lcm

import rtm_repair_memodaydory_platy as base

SETTINGS = (
    (Q(0), Q(0), Q(0)),
    (Q(1, 8), Q(3, 16), Q(1, 4)),
    (Q(3, 16), Q(1, 16), Q(1, 2)),
    (Q(1, 2), Q(3, 8), Q(1)),
)
GRID = tuple(Q(k, 16) for k in (1, 3, 5, 7, 9))
PAIRS = tuple(product(range(2), repeat=2))


def signals(fresh, other, copy):
    def channel(d, s, t):
        a, b = d ^ s, d ^ t
        return (fresh if a else 1 - fresh) * (
            copy * (a == b) + (1 - copy) * (other if b else 1 - other)
        )

    return tuple(tuple(channel(d, *pair) for pair in PAIRS) for d in range(2))


def envelopes(e, d):
    l = max(0, e + d - 1)
    m = e * d
    h = min(e, d)
    return ((l, h), ((l + m) / 2, (m + h) / 2), (l, m))


def integer_law(e, d, x, price, p):
    # Exact integer scores with one common scale. Fall back to arbitrary
    # precision integers: the demonstration is not a fixed word-size claim.
    q = lcm(e.denominator, d.denominator, x.denominator)
    r = lcm(*(v.denominator for row in p for v in row))
    e, d, x = map(int, (e * q, d * q, x * q))
    gains = []
    costs = []
    for a, b in zip(*p, strict=True):
        u, v = int(r * a), int(r * b)
        gains.append(
            ((2 * e + d - q - 2 * x) * u + (d - 2 * x) * v) * price.denominator
        )
        costs.append(((q - d) * u + d * v) * price.numerator)
    scale = q * r * price.denominator
    if sum(costs) != scale * price:
        raise ArithmeticError("signal mass")
    return gains, costs, scale


def solve(e, d, x, price, p):
    gains, cost, scale = integer_law(e, d, x, price, p)

    def leaf(value):
        return (max(0, value), str(int(value > 0)))

    branches = []
    total = -sum(cost)
    for i in (0, 2):
        m, n = gains[i : i + 2]
        no, bit = leaf(m + n)
        a, first = leaf(m)
        b, second = leaf(n)
        with_second = a + b - cost[i] - cost[i + 1]
        if with_second > no:
            total += with_second
            branches.append(first + second)
        else:
            total += no
            branches.append(bit)
    before, immediate = leaf(sum(gains))
    return (
        ("/".join(branches), Q(total, scale))
        if total > before
        else (immediate, Q(before, scale))
    )


def reference(e, d, x, price, p):
    # Independent expansion over latent events. Code 00,01,10,11 for E,D.
    weights = base.joint(e, d, x)
    hits = [Q(0)] * 4
    mass = [Q(0)] * 4
    for (error, drift), w in zip(PAIRS, weights, strict=True):
        for i, likelihood in enumerate(p[drift]):
            mass[i] += w * likelihood
            hits[i] += w * likelihood * (drift != error)
    result = {}
    for tree in base.TREES:
        success = Q(0)
        calls = Q(0)
        for j, (a, b) in enumerate(PAIRS):
            bit, n = base.tree_action(tree, a, b)
            success += hits[j] if bit else mass[j] - hits[j]
            calls += mass[j] * n
        result[tree] = base.Score(success, calls, success - calls * price)
    return result


def counterexample():
    # d=3/8, e=x=1/8. Signal 1 catches half the drifts, no false
    # positives. Signal 2 copies it. All semantic errors occur in the
    # caught subset; retain exactly the same two marginal channels.
    p = ((Q(1), Q(0), Q(0), Q(0)), (Q(1, 2), Q(0), Q(0), Q(1, 2)))
    price = Q(1, 32)
    action, predicted = solve(Q(1, 8), Q(3, 8), Q(1, 8), price, p)
    counts = {(0, 0, 0): 10, (1, 1, 1): 2, (0, 1, 1): 1, (0, 1, 0): 3}
    gain = Q(0)
    for (error, drift, z), w in counts.items():
        bit, n = base.tree_action(action, z, z)
        gain += Q(w, 16) * (int(bit == error ^ drift) - int(error == drift) - n * price)
    assert action == "0/1" and predicted > 0 and gain < 0
    return {
        "tree": action,
        "assumed": predicted,
        "actual": gain,
        "event_counts_E_D_first": [[*k, v] for k, v in counts.items()],
    }


def audit():
    summary = Counter()
    by_interval = [Counter() for _ in range(3)]
    violation = None
    for e, d, setting, price in product(GRID, GRID, SETTINGS, (Q(1, 128), Q(1, 32))):
        p = signals(*setting)
        for i, (lo, hi) in enumerate(envelopes(e, d)):
            summary["cases"] += 1
            t, gain = solve(e, d, hi, price, p)
            left = reference(e, d, lo, price, p)
            right = reference(e, d, hi, price, p)
            chosen = base.choose([left, right], relative=True)
            assert t == chosen and gain == right[t].net - right[base.KEEP].net >= 0
            for s in base.TREES:
                assert left[s].calls == right[s].calls
                assert (
                    left[s].net - left[base.KEEP].net
                    >= right[s].net - right[base.KEEP].net
                )
                summary["tree_checks"] += 1
            for a, b in PAIRS:
                assert base.tree_action(t, a, b) == base.tree_action(chosen, a, b)
                summary["signal_checks"] += 1
            by_interval[i]["ask" if "/" in t else "stop_" + t] += 1
            if not i and e >= d / 2:
                summary["hypothesis"] += 1
                if 2 * e <= 1 + d:
                    assert t == "0"
                    summary["narrower"] += 1
                if "/" in t:
                    summary["violations"] += 1
                    if violation is None:
                        violation = {
                            "e": e,
                            "d": d,
                            "noise": setting,
                            "price": price,
                            "tree": t,
                            "gain": gain,
                        }
    return {
        "counts": summary,
        "rules": by_interval,
        "qualification": violation,
        "dependence": counterexample(),
        "proof": __doc__,
    }


if __name__ == "__main__":
    print(json.dumps(audit(), default=str, indent=2, sort_keys=True))
