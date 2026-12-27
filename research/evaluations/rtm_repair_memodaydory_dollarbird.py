"""DOLLARBIRD. Optimize new purchases after correcting the original history."""

import json
from collections import Counter
from fractions import Fraction as Q
from functools import cache
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_greenbul as g

CAPS = (3, 4, 5)


class Future(NamedTuple):
    mass: int
    hits: int
    checks: int


@cache
def future(weights, left):
    """Unnormalized integer moments including the unused response slots."""
    value, kind = g.plan(weights, left)
    mass = sum(weights) * 32**left
    if kind is None:
        result = Future(mass, g.decide(weights)[1] * 32**left, 0)
    else:
        # Even if this kind was visited earlier, each response is a fresh event.
        a, b = (future(g.update(weights, kind, x), left - 1) for x in g.SIGNS)
        result = Future(a.mass + b.mass, a.hits + b.hits, mass + a.checks + b.checks)
    assert result.mass == mass
    assert g.PRICE_DENOM * result.hits - result.checks == value
    return result


def accumulate(totals, continuation, original, scale=1):
    totals["mass"] += continuation.mass * scale
    totals["hits"] += continuation.hits * scale
    totals["original"] += continuation.mass * original * scale
    totals["extra"] += continuation.checks * scale


def metrics(totals, denominator):
    assert totals["mass"] == denominator
    accuracy = Q(totals["hits"], denominator)
    original = Q(totals["original"], denominator)
    extra = Q(totals["extra"], denominator)
    checks = original + extra
    cost = checks / g.PRICE_DENOM
    return {
        "accuracy": accuracy,
        "original": original,
        "extra": extra,
        "checks": checks,
        "cost": cost,
        "net": accuracy - cost,
    }


def difference(row, baseline):
    delta = {k: row[k] - baseline[k] for k in ("accuracy", "checks", "cost", "net")}
    return {
        "delta": delta,
        "accuracy_tie": delta["accuracy"] == 0,
        "cost_tie": delta["cost"] == 0,
        "net_tie": delta["net"] == 0,
    }


def study():
    stop = Counter()
    clean = {cap: Counter() for cap in CAPS}
    resumed = {cap: Counter() for cap in CAPS}
    for ordinary in product(g.SIGNS, repeat=3):
        initial = (1,) * len(g.STATES)
        for kind, x in enumerate(ordinary):
            initial = g.update(initial, kind, x, ordinary=True)

        for cap in CAPS:
            reference = future(initial, cap)
            # Without a correction every purchase belongs to the original policy.
            clean[cap].update(
                mass=reference.mass, hits=reference.hits, original=reference.checks
            )

        for leaf in g.paths(initial, corrupt=True):
            spent = len(leaf.choices)
            weights = leaf.actual_weights
            assert g.decide(weights)[0] == leaf.corrected
            accumulate(stop, future(weights, 0), spent, 32 ** (g.BUDGET - spent))
            for cap in CAPS:
                accumulate(resumed[cap], future(weights, cap - spent), spent)

    def summarize(totals, cap):
        result = metrics(totals, len(g.STATES) * 32 ** (3 + cap))
        assert result["checks"] <= cap
        return result

    baseline = summarize(clean[g.BUDGET], g.BUDGET)

    def report(totals, cap):
        row = summarize(totals, cap)
        return {**row, "vs_clean3": difference(row, baseline)}

    stopped = report(stop, g.BUDGET)
    previous = stopped["net"]
    rows = {}
    for cap in CAPS:
        continued = report(resumed[cap], cap)
        optimal = report(clean[cap], cap)
        assert continued["original"] == stopped["original"]
        assert previous <= continued["net"] <= optimal["net"]
        previous = continued["net"]
        rows[str(cap)] = {
            "resumed": continued,
            "clean": optimal,
            "resumed_vs_clean": difference(continued, optimal),
        }
    return {"stop": stopped, "rows": rows, "price": Q(1, g.PRICE_DENOM)}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, separators=(",", ":"), default=str))
