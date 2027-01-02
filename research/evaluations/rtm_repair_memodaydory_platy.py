"""PLATY. Exact overlap uncertainty in a synthetic two-check policy.

Training uses only n, the number of coincident errors in 16 iid pairs.
Shrinkage averages the clipped estimate and the independent overlap.
For independent training, both reset and the opposite side map to the
same independent joint law as persistence. Coincident tests are grouped.
Fresh conditional hits and costs are expectations over one new case.
Loss mass instead integrates over n for which that conditional expected
value falls below keeping the answer. It is not a per-answer loss rate.

The first sensor reports D with error 1/4. A fresh second error is 1/8,
except that the shared mode copies the first error with probability 3/4.
Each deterministic tree's net, and its net minus keeping the original,
are affine in the overlap. Both worst cases are attained at endpoints,
possibly different ones. The relative maximin tree guarantees nonnegative
gain since keeping the original is feasible. This guarantee assumes the
given marginals and channels. The oracle knows the test overlap and serves
only to quantify forgone gains. No conclusions about prior device runs.
"""

import json
from fractions import Fraction as Q
from itertools import product
from math import comb
from typing import NamedTuple

N = 16
PRICE = Q(1, 64)
LEAVES = ("0", "1")
BRANCHES = LEAVES + ("00", "01", "10", "11")
TREES = LEAVES + tuple(a + "/" + b for a, b in product(BRANCHES, repeat=2))
BITS = (0, 1)
KEEP = "0"


class Score(NamedTuple):
    hits: Q
    calls: Q
    net: Q


def tree_action(tree, first, second):
    if tree in LEAVES:
        return int(tree), 0
    branch = tree.split("/")[first]
    return int(branch[second if len(branch) == 2 else 0]), len(branch)


def joint(e, d, x):
    cells = (1 - e - d + x, d - x, e - x, x)
    if min(cells) < 0:
        raise ValueError("infeasible overlap")
    return cells


def sensor_noise(copy):
    if not 0 <= copy <= 1:
        raise ValueError("copy probability")
    for a, b in product(BITS, repeat=2):
        p = Q(1 if a else 3, 4)
        q = Q(1 if b else 7, 8)
        yield a, b, p * (copy * (a == b) + (1 - copy) * q)


def scores(e, d, x, copy, price=PRICE):
    """Explicit binary latent expansion. A skipped sensor has no influence."""
    cases = []
    for (error, drift), p in zip(product(BITS, repeat=2), joint(e, d, x), strict=True):
        for a, b, q in sensor_noise(copy):
            cases.append((drift ^ a, drift ^ b, error ^ drift, p * q))
    assert sum(mass for _, _, _, mass in cases) == 1
    result = {}
    for tree in TREES:
        hits = calls = Q(0)
        for first, second, correction, mass in cases:
            bit, count = tree_action(tree, first, second)
            hits += mass * (bit == correction)
            calls += mass * count
        result[tree] = Score(hits, calls, hits - price * calls)
    assert result[KEEP] == Score(1 - e - d + 2 * x, 0, 1 - e - d + 2 * x)
    return result


def choose(laws, relative=False):
    """Optimize the smaller payoff, then fewer calls, then lexical order."""

    def key(tree):
        worst = min(law[tree].net - (law[KEEP].net if relative else 0) for law in laws)
        return -worst, laws[0][tree].calls, tree

    return min(laws[0], key=key)


def interpolate(laws, fraction):
    lo, hi = laws
    return {
        tree: Score(
            *(a + fraction * (b - a) for a, b in zip(lo[tree], hi[tree], strict=True))
        )
        for tree in lo
    }


def binomial(n, x):
    row = [comb(n, k) * x**k * (1 - x) ** (n - k) for k in range(n + 1)]
    assert sum(row) == 1
    return row


def estimates(n, low, high, independent):
    fitted = min(high, max(low, Q(n, N)))
    return fitted, (fitted + independent) / 2


def summarize(trees, probabilities, truth, oracle):
    """Average scores over counts and also record count-specific losses."""
    rows = [truth[t] for t in trees]
    base = truth[KEEP]
    top = truth[oracle]
    assert len(rows) == len(probabilities)
    hits, calls, net = (
        sum(p * value for p, value in zip(probabilities, col, strict=True))
        for col in zip(*rows, strict=True)
    )
    assert net == hits - PRICE * calls
    result = {
        "hits": hits,
        "calls": calls,
        "net": net,
        "fee": PRICE * calls,
        "hit_gain": hits - base.hits,
        "net_gain": net - base.net,
        "missed_oracle_net": top.net - net,
    }
    for name in ("hits", "net"):
        deltas = [getattr(row, name) - getattr(base, name) for row in rows]
        lost = [k for k, diff in enumerate(deltas) if diff < 0]
        result[name + "_loss_counts"] = lost
        result[name + "_loss_probability"] = sum((probabilities[k] for k in lost), Q(0))
        result[name + "_expected_shortfall"] = sum(
            (-probabilities[k] * deltas[k] for k in lost), Q(0)
        )
    assert result["missed_oracle_net"] >= 0
    return result


def case(e, d, copy):
    lo, hi = max(Q(0), e + d - 1), min(e, d)
    idle = e * d
    points = ((lo + idle) / 2, idle, (hi + idle) / 2)
    bounds = (scores(e, d, lo, copy), scores(e, d, hi, copy))
    assert all(bounds[0][t].calls == bounds[1][t].calls for t in TREES)

    def at(x):
        return interpolate(bounds, (x - lo) / (hi - lo))

    policies = {"empirical": [], "shrink": []}
    for k in range(N + 1):
        fitted, shrunk = estimates(k, lo, hi, idle)
        policies["empirical"].append(choose([at(fitted)]))
        policies["shrink"].append(choose([at(shrunk)]))
    fixed = {
        "independent": choose([at(idle)]),
        "maximin_net": choose(bounds),
        "maximin_gain": choose(bounds, relative=True),
        "keep": KEEP,
    }
    for name, tree in fixed.items():
        policies[name] = [tree] * (N + 1)
    used = sorted({t for row in policies.values() for t in row})
    guarantees = {
        t: {
            "worst_net": min(law[t].net for law in bounds),
            "worst_gain": min(law[t].net - law[KEEP].net for law in bounds),
        }
        for t in used
    }
    assert guarantees[fixed["maximin_gain"]]["worst_gain"] >= 0
    names = ("low", "independent", "high")
    truth = [scores(e, d, x, copy) for x in points]
    assert all(at(x) == law for x, law in zip(points, truth, strict=True))
    oracles = [choose([law]) for law in truth]
    tests = {
        name: {
            "overlap": x,
            "oracle": oracle,
            "oracle_net": law[oracle].net,
            "oracle_gain": law[oracle].net - law[KEEP].net,
            "by_tree": {t: law[t]._asdict() for t in used},
        }
        for name, x, oracle, law in zip(names, points, oracles, truth, strict=True)
    }
    weights = {name: binomial(N, x) for name, x in zip(names, points, strict=True)}
    trials = []
    for i, start in enumerate(names):
        regimes = {}
        for transition, j in (("stay", i), ("reset", 1), ("opposite", 2 - i)):
            regimes.setdefault(j, []).append(transition)
        for j, transitions in regimes.items():
            values = {
                name: summarize(trees, weights[start], truth[j], oracles[j])
                for name, trees in policies.items()
            }
            safe = values["maximin_gain"]
            assert not safe["net_loss_counts"] and safe["net_gain"] >= 0
            trials.append(
                {
                    "train": start,
                    "test": names[j],
                    "regimes": transitions,
                    "policies": values,
                }
            )
    return {
        "e": e,
        "d": d,
        "copy": copy,
        "overlap_bounds": [lo, hi],
        "tree_by_count": policies,
        "guarantees_by_tree": guarantees,
        "binomial_by_train": weights,
        "test_laws": tests,
        "trials": trials,
    }


def summary(cases):
    """Condition counts only. No consensus prior over hypothetical regimes."""
    trials = [trial for row in cases for trial in row["trials"]]

    def subset(rows):
        result = {}
        for name in rows[0]["policies"]:
            values = [t["policies"][name] for t in rows]
            result[name] = {
                "mean_net_below_keep_conditions": sum(
                    v["net_gain"] < 0 for v in values
                ),
                "mean_hits_below_keep_conditions": sum(
                    v["hit_gain"] < 0 for v in values
                ),
                "countwise_net_loss_possible_conditions": sum(
                    bool(v["net_loss_counts"]) for v in values
                ),
                "mean_net_above_keep_conditions": sum(
                    v["net_gain"] > 0 for v in values
                ),
                "worst_mean_net_gain": min(v["net_gain"] for v in values),
                "greatest_mean_gap_to_oracle": max(
                    v["missed_oracle_net"] for v in values
                ),
                "missed_positive_oracle_gain_entirely": sum(
                    v["net_gain"] == 0 and v["missed_oracle_net"] > 0 for v in values
                ),
            }
        return {"distinct_conditions": len(rows), "policies": result}

    return {
        "all": subset(trials),
        "independent_train_and_test": subset(
            [t for t in trials if t["train"] == t["test"] == "independent"]
        ),
        "shift": subset([t for t in trials if t["train"] != t["test"]]),
    }


def main():
    cases = [
        case(e, d, copy)
        for e, d, copy in product(
            (Q(1, 8), Q(1, 4), Q(3, 8)), (Q(1, 8), Q(3, 8)), (Q(0), Q(3, 4))
        )
    ]
    print(
        json.dumps(
            {
                "scope": __doc__,
                "train_size": N,
                "cost": PRICE,
                "trees": len(TREES),
                "summary": summary(cases),
                "cases": cases,
            },
            default=str,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
