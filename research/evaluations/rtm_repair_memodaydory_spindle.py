"""SPINDLE. Compare Bayes decisions given a histogram or four sample moments."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import pairwise, product
from math import comb, lcm, prod

import rtm_repair_memodaydory_davis as d

# Index order is F different, then F equal, each with 0, 1 and 2 errors.
KERNEL = (-1, -2, -1, 1, 2, 1)


def recover(summary, equal):
    """Within each F agreement stratum recover count, sum of b and sum of c."""
    n, a, g, b, c = summary
    u_total = 2 * equal - n
    counts = []
    for u in (-1, 1):
        size = (n + u * u_total) // 2
        first = (b + u * a) // 2
        second = (c + u * g) // 2
        even = (size + second) // 2
        counts.extend(((even + first) // 2, size - even, (even - first) // 2))
    if min(counts) < 0 or d.mix(counts, d.ROWS) != summary or sum(counts[3:]) != equal:
        raise ValueError("inconsistent empirical moments and agreement count")
    return tuple(counts)


def beliefs(n, grid):
    """Include multinomial multiplicities before pooling by observed moments."""
    bins = [d.histogram(d.ep.law(*world)) for world in grid]
    scale = lcm(*(x.denominator for row in bins for x in row))
    rows = [tuple(int(x * scale) for x in row) for row in bins]
    moments = [d.mix(row, d.ROWS) for row in rows]
    groups = defaultdict(dict)
    for sample, h, mult in d.histories(n):
        summary = d.mix(h, d.ROWS)
        if recover(summary, sum(h[3:])) != h:
            raise ArithmeticError("inverse")
        weights = [mult * prod(row[i] for i in sample) for row in rows]
        joint = d.mix(weights, moments)
        if joint[0] <= 0:
            raise ArithmeticError("zero mass histogram")
        groups[summary][h] = joint
    denom = len(grid) * scale ** (n + 1)
    if sum(v[0] for group in groups.values() for v in group.values()) != denom:
        raise ArithmeticError("prior normalization")
    return groups, denom


def pool(group):
    return tuple(map(sum, zip(*group.values(), strict=True)))


def normalized(m):
    return tuple(Q(x, m[0]) for x in m[1:])


def decision(kind, m):
    # DAVIS labels preserve stop, Z, E, then lexicographic answer priority.
    return max(d.labels(kind), key=lambda name: d.scores(kind, name, m)[-1])


def measure(kind, groups, denom):
    totals = {key: [0] * 4 for key in ("full", "pooled", "plugin")}
    split_policy = split_first = strict_groups = strict_hist = lost = changed = 0
    max_gap = 0
    witness = None
    for observed, group in groups.items():
        merged = pool(group)
        pooled = decision(kind, merged)
        plugin = decision(kind, observed)
        plans = {h: decision(kind, m) for h, m in group.items()}
        split_policy += len(set(plans.values())) > 1
        split_first += len({name.split()[0] for name in plans.values()}) > 1
        gap = 0
        for h, m in group.items():
            full = plans[h]
            changed += (full != pooled) * m[0]
            delta = d.scores(kind, full, m)[-1] - d.scores(kind, pooled, m)[-1]
            if delta < 0:
                raise ArithmeticError("negative regret")
            gap += delta
            strict_hist += delta > 0
            lost += (delta > 0) * m[0]
            for key, name in (("full", full), ("pooled", pooled), ("plugin", plugin)):
                for i, x in enumerate(d.scores(kind, name, m)):
                    totals[key][i] += x
        strict_groups += gap > 0
        if gap > max_gap:
            max_gap = gap
            witness = {
                "sample_sums": observed[1:],
                "pooled": pooled,
                "weighted_loss": Q(gap, 128 * denom),
                "members": [
                    {
                        "histogram": h,
                        "mass": Q(m[0], denom),
                        "full": plans[h],
                        "loss_given_histogram": Q(
                            d.scores(kind, plans[h], m)[-1]
                            - d.scores(kind, pooled, m)[-1],
                            128 * m[0],
                        ),
                    }
                    for h, m in group.items()
                ],
            }
    values = {
        k: dict(zip(d.FIELDS, (Q(v, 128 * denom) for v in row), strict=True))
        for k, row in totals.items()
    }
    if not values["full"]["net"] >= values["pooled"]["net"] >= values["plugin"]["net"]:
        raise ArithmeticError("Bayes ordering")
    return {
        "kind": kind,
        **values,
        "full_minus_pooled": values["full"]["net"] - values["pooled"]["net"],
        "pooled_minus_plugin": values["pooled"]["net"] - values["plugin"]["net"],
        "groups_with_distinct_policy": split_policy,
        "groups_with_distinct_first": split_first,
        "groups_with_strict_loss": strict_groups,
        "histograms_with_strict_loss": strict_hist,
        "full_pooled_disagreement": Q(changed, denom),
        "strict_loss_probability": Q(lost, denom),
        "largest_weighted_loss": witness,
    }


def study():
    n = 8
    cases = {}
    for label, pairs in (
        ("mixed", product(d.NOISE, d.EDGE)),
        ("default", [d.ep.DEFAULT]),
    ):
        grid = [(e, w, s) for e, w in pairs for s in (-1, 0, 1)]
        groups, denom = beliefs(n, grid)
        count = sum(map(len, groups.values()))
        if count != comb(n + 5, 5):
            raise ArithmeticError("incomplete enumeration")
        for group in groups.values():
            ordered = sorted(group, key=lambda h: sum(h[3:]))
            for left, right in pairwise(ordered):
                if tuple(y - x for x, y in zip(left, right, strict=True)) != KERNEL:
                    raise ArithmeticError("unexpected collision")
        cases[label] = {
            "worlds": len(grid),
            "histograms": count,
            "summaries": len(groups),
            "collision_groups": sum(len(g) > 1 for g in groups.values()),
            "largest_group": max(map(len, groups.values())),
            "distinct_posterior_moment_groups": sum(
                len({normalized(v) for v in g.values()}) > 1 for g in groups.values()
            ),
            "collision_probability": Q(
                sum(pool(g)[0] for g in groups.values() if len(g) > 1), denom
            ),
            "rows": [measure(k, groups, denom) for k in d.ep.KINDS],
        }
    return {
        "study": "SPINDLE",
        "n": n,
        "kernel": KERNEL,
        "extra_statistic": "count of tools with F1=F2",
        "cases": cases,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str))
