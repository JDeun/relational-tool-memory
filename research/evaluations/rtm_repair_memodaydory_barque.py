"""BARQUE. Spend eight paired observations before seeing the current request."""

import json
from collections import defaultdict
from fractions import Fraction as F
from functools import cache
from itertools import product
from typing import NamedTuple

import rtm_repair_memodaydory_caprail as c
import rtm_repair_memodaydory_crosstree as s

STEPS = s.BUDGET // 2
POLICIES = ("optimal", "fresh", "twice", "any", "both")
AMBIGUOUS = 1
HALF = F(1, 2)


class Branch(NamedTuple):
    low: F
    high: F
    ratio: F


def branch(low, high):
    if min(low, high) <= 0:
        raise ValueError("Both transfer rates must allow this observation")
    return Branch(low, high, high / low)


def pair(a, b):
    return branch(*(s.pair_likelihood(a, b, r) for r in c.RATES))


@cache
def first():
    obs = s.observations(1)
    return {(i, j): pair(a, b) for i, a in enumerate(obs) for j, b in enumerate(obs)}


def joint(previous):
    """Unconditional weights of two visits. Products are inside the law sum."""
    obs = s.observations(1)
    a, b = (obs[i] for i in previous)
    for i, j in product(range(3), repeat=2):
        x = tuple(a[k] * obs[i][k] for k in range(2))
        y = tuple(b[k] * obs[j][k] for k in range(2))
        if any(x) and any(y):
            yield (i, j), pair(x, y)


@cache
def repeated(previous):
    """Combine two-visit likelihoods with identical posterior odds."""
    rows = defaultdict(F)
    for _, p in joint(previous):
        rows[p.ratio] += p.low
    result = tuple(branch(p, p * r) for r, p in rows.items())
    old = first()[previous]
    if any(sum(p[i] for p in result) != old[i] for i in range(2)):
        raise ArithmeticError("Second visit changed the first marginal")
    return result


@cache
def conditional(previous):
    """Single-step transition for forward replay, given a specific first visit."""
    old = first()[previous]
    return tuple(branch(p.low / old.low, p.high / old.high) for _, p in joint(previous))


def verify_transitions():
    # A full two-visit history coarsens to the m=2 CROSSTREE law.
    counts = defaultdict(F)
    for previous in first():
        for second, p in joint(previous):
            classes = tuple(
                j if i == AMBIGUOUS else i
                for i, j in zip(previous, second, strict=True)
            )
            for r in range(2):
                counts[classes, r] += p[r]
    obs = s.observations(2)
    for i, j in product(range(3), repeat=2):
        p = pair(obs[i], obs[j])
        if any(counts[(i, j), r] != p[r] for r in range(2)):
            raise ArithmeticError("Pair law was not preserved on repetition")


def request_net(z):
    """Analytic Bayes value before the current uniform input arrives."""
    # At 01, 10 and 11 the positive answer is optimal even after a probe.
    # At 00 either answer is possible, and the extra probe has three regimes.
    gain = z / 9 if z <= F(1, 3) else (4 * z - 1) / 9 if z <= HALF else 2 * (1 - z) / 9
    best = max((1 + z) / 3, (2 - z) / 3)
    return (7 + z) / 12 + (best + max(F(0), gain - c.COST)) / 4


@cache
def endpoint(mode, odds):
    # The source evidence is drawn only after calibration ends.
    estimate = s.predicted_rate(odds)
    plan = s.plan(mode, estimate)
    rows = tuple(s.payoff(mode, r, plan) for r in c.RATES)
    analytic = sum(
        sum(obs) * request_net(s.target_probability(estimate, obs)) / 2
        for obs in s.sources(mode)
    )
    if analytic * (1 + odds) != rows[0]["net"] + odds * rows[1]["net"]:
        raise ArithmeticError("Terminal value disagrees with request enumeration")
    return rows


def wants_repeat(policy, previous):
    """None means choose by value, without observing this pair again first."""
    if policy == "optimal":
        return None
    if policy == "fresh":
        return False
    if policy == "twice":
        return True
    if policy == "any":
        return AMBIGUOUS in previous
    if policy == "both":
        return previous == (AMBIGUOUS, AMBIGUOUS)
    raise ValueError("Unknown policy")


def prefer_repeat(odds, fresh, again):
    # Each vector already includes the likelihood of the first observation.
    return again[0] + odds * again[1] > fresh[0] + odds * fresh[1]


def backward(mode, policy, steps):
    """Bellman recursion between fresh pairs, with a choice after visit one.

    Each return value carries both conditional utilities for one policy.
    Use their posterior mixture, never the true rate, to make a decision.
    """
    choices = {}

    @cache
    def solve(n, odds):
        if not n:
            a, b = endpoint(mode, odds)
            return a["net"], b["net"]
        low = high = F(0)
        for previous, p in first().items():
            updated = odds * p.ratio
            forced = wants_repeat(policy, previous) if n > 1 else False
            if forced is not True:
                a, b = solve(n - 1, updated)
                fresh = (p.low * a, p.high * b)
            if forced is not False:
                x = y = F(0)
                for q in repeated(previous):
                    a, b = solve(n - 2, odds * q.ratio)
                    x += q.low * a
                    y += q.high * b
                again = (x, y)
            use = prefer_repeat(odds, fresh, again) if forced is None else forced
            choices[n - 1, updated, previous] = use
            a, b = again if use else fresh
            low += a
            high += b
        return low, high

    values = solve(steps, F(1))
    solve.cache_clear()
    return values, choices


def forward(mode, rate_index, steps, choices):
    """Replay frozen actions one step at a time under one true rate."""
    dist = {(F(1), None): F(1)}
    pairs = F(0)
    for n in range(steps, 0, -1):
        out = defaultdict(F)
        for (odds, previous), mass in dist.items():
            if previous is None:
                pairs += mass
                for seen, p in first().items():
                    updated = odds * p.ratio
                    revisit = choices[n - 1, updated, seen]
                    out[updated, seen if revisit else None] += mass * p[rate_index]
            else:
                for p in conditional(previous):
                    out[odds * p.ratio, None] += mass * p[rate_index]
        if sum(out.values()) != 1:
            raise ArithmeticError("Incomplete forward step")
        dist = out
    scores = dict.fromkeys(c.METRICS, F(0))
    for (odds, previous), mass in dist.items():
        if previous is not None:
            raise ArithmeticError("Unfinished revisit")
        for k, v in endpoint(mode, odds)[rate_index].items():
            scores[k] += mass * v
    if not (steps + 1) // 2 <= pairs <= steps:
        raise ArithmeticError("Invalid expected number of distinct pairs")
    return {**scores, "pairs": pairs}


def evaluate(mode, policy, steps=STEPS):
    values, choices = backward(mode, policy, steps)
    rows = {}
    for i, r in enumerate(c.RATES):
        score = forward(mode, i, steps, choices)
        if score["net"] != values[i]:
            raise ArithmeticError("Forward and Bellman values disagree by true rate")
        rows[str(r)] = score
    prior = {k: (rows["1/4"][k] + rows["3/4"][k]) / 2 for k in rows["1/4"]}
    return {**rows, "prior": prior}


def panel(mode):
    results = {name: evaluate(mode, name) for name in POLICIES}
    # Independent fixed-depth calculation from public probabilities alone.
    for name, m in (("fresh", 1), ("twice", 2)):
        histories, _ = s.histories(m)
        for r in c.RATES:
            fixed = s.expected(mode, r, histories[r]["bayes"])
            if results[name][str(r)] != {**fixed, "pairs": F(STEPS, m)}:
                raise ArithmeticError("Fixed-depth comparison mismatch")
    data = {
        key: {name: rows[key] for name, rows in results.items()}
        for key in ("1/4", "3/4", "prior")
    }
    comparison = {}
    for key, rows in data.items():
        comparison[key] = {}
        for metric in ("net", "accuracy"):
            margin = rows["optimal"][metric] - max(
                rows[name][metric] for name in POLICIES[1:]
            )
            comparison[key][metric] = {"margin": margin, "strict": margin > 0}
    if comparison["prior"]["net"]["margin"] < 0:
        raise ArithmeticError("Adaptive policy dominated in expectation")
    return data, comparison


def report():
    verify_transitions()
    data, comparison = {}, {}
    for mode in s.SOURCES:
        data[mode], comparison[mode] = panel(mode)
    return {"steps": STEPS, "cost": c.COST, "bySource": data, "comparison": comparison}


if __name__ == "__main__":
    print(json.dumps(report(), default=str, indent=2, sort_keys=True))
