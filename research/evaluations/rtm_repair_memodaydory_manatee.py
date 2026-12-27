"""MANATEE. Finite-horizon control with fresh tool bits and a shared regime."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import gcd
from typing import NamedTuple

import rtm_repair_memodaydory_pikeperch as p

FEE = Q(1, 8)
REGIMES = tuple(p.prior(lam) for lam in p.RATES)
BASE = sum(REGIMES[0])
MODES = ("future", "greedy", "forget")


def reduce_odds(a, b):
    d = gcd(a, b)
    return a // d, b // d


@cache
def evidence(path):
    """Likelihood numerators under each regime. No answer key is observed."""

    def weights(initial):
        for command, reply in path:
            initial = p.observe(initial, command, reply)
        return initial

    return tuple(weights(row) for row in REGIMES)


@cache
def masses(path):
    return tuple(map(sum, evidence(path)))


def update(odds, path):
    a, b = masses(path)
    return reduce_odds(odds[0] * a, odds[1] * b)


def posterior(odds, path=()):
    lo, hi = evidence(path)
    return tuple(odds[0] * x + odds[1] * y for x, y in zip(lo, hi, strict=True))


class Candidate(NamedTuple):
    total: Q
    now: Q
    calls: Q
    plan: p.Plan


class Decision(NamedTuple):
    plan: p.Plan
    value: Q
    immediate_loss: Q
    forced_change_gain: Q


def leaf(odds, left, path):
    # Return unconditionally weighted contribution of this terminal branch.
    weights = posterior(odds, path)
    hits, answers = p.terminal(weights, 4)
    den = sum(odds) * BASE * 8 ** len(path)
    mass = Q(sum(weights), den)
    calls = len(path) * mass
    now = Q(hits, den) - FEE * calls
    future = optimal(update(odds, path), left - 1).value
    return now + mass * future, now, calls, answers


def alternatives(odds, left):
    total, now, calls, answers = leaf(odds, left, ())
    yield Candidate(total, now, calls, p.Plan(-1, -1, -1, (answers,) * 4))
    for first in p.COMMANDS:
        branches = []
        for bit in (0, 1):
            path = ((first, bit),)
            total, now, calls, answers = leaf(odds, left, path)
            choices = {p.STOP: (total, now, calls, (answers, answers))}
            for second in p.COMMANDS:
                a, b = (leaf(odds, left, path + ((second, r),)) for r in (0, 1))
                choices[second] = (a[0] + b[0], a[1] + b[1], a[2] + b[2], (a[3], b[3]))
            branches.append(choices)
        for x, y in product(p.OPTIONS, repeat=2):
            a, b = branches[0][x], branches[1][y]
            plan = p.Plan(first, x, y, a[3] + b[3])
            yield Candidate(a[0] + b[0], a[1] + b[1], a[2] + b[2], plan)


@cache
def optimal(odds, left):
    if left < 1:
        raise ValueError("positive remaining horizon required")
    if left == 1:
        weights = posterior(odds)
        plan = p.solve(weights, 4, FEE)
        return Decision(plan, p.evaluate(plan, weights).net(FEE), Q(), Q())
    # Enumerate the 1+5*6^2 action trees. Current expected checks break
    # ties; future checks have no independent role in the tie order.
    pool = list(alternatives(odds, left))
    best = min(pool, key=lambda v: (-v.total, v.calls, v.plan[:3]))
    immediate = min(pool, key=lambda v: (-v.now, v.calls, v.plan[:3]))
    if immediate.plan != optimal(odds, 1).plan:
        raise ArithmeticError("one-tool tie policy disagrees")
    compatible = max(v.total for v in pool if v.now == immediate.now)
    return Decision(
        best.plan, best.total, immediate.now - best.now, best.total - compatible
    )


def leaves(plan):
    if plan.first == p.STOP:
        yield ()
        return
    for bit in (0, 1):
        first = ((plan.first, bit),)
        second = p.command(plan, bit)
        if second == p.STOP:
            yield first
        else:
            for reply in (0, 1):
                yield first + ((second, reply),)


def stage_value(odds, mode, left):
    return optimal(odds, left if mode == "future" else 1)


def replay(initial, actual, mode, horizon):
    """Forward sum over reachable command-response paths under one true regime."""
    live = {(initial, None): Q(1)}
    totals = defaultdict(Q)
    stages = []
    for t in range(horizon):
        next_live = defaultdict(Q)
        metrics = dict.fromkeys(
            (
                "hits",
                "calls",
                "net",
                "posterior_unchanged",
                "new_plan",
                "same_plan_no_information",
                "vs_greedy",
                "strict_change_required",
                "immediate_sacrifice",
            ),
            Q(),
        )
        actions = defaultdict(Q)
        for (odds, previous), prob in live.items():
            decision = stage_value(odds, mode, horizon - t)
            plan = decision.plan
            signature = plan[:3]
            actions[signature] += prob
            metrics["new_plan"] += prob * int(
                previous is not None and previous != signature
            )
            metrics["vs_greedy"] += prob * int(signature != optimal(odds, 1).plan[:3])
            metrics["strict_change_required"] += prob * int(
                decision.forced_change_gain > 0
            )
            metrics["immediate_sacrifice"] += prob * decision.immediate_loss
            # Sample space resets to a fresh bit vector for every tool.
            score = p.evaluate(plan, REGIMES[actual])
            metrics["hits"] += prob * score.hits
            metrics["calls"] += prob * score.calls
            metrics["net"] += prob * score.net(FEE)
            for path in leaves(plan):
                weight = prob * Q(masses(path)[actual], BASE * 8 ** len(path))
                learned = update(odds, path)
                if learned == odds:
                    metrics["posterior_unchanged"] += weight
                    if (
                        t + 1 < horizon
                        and stage_value(odds, mode, horizon - t - 1).plan[:3]
                        == signature
                    ):
                        metrics["same_plan_no_information"] += weight
                # Never send the current tool's posterior bits to the next one.
                after = initial if mode == "forget" else learned
                next_live[after, signature] += weight
        if sum(next_live.values()) != 1 or sum(actions.values()) != 1:
            raise ArithmeticError("lost reachable histories")
        for k, v in metrics.items():
            totals[k] += v
        stages.append({"metrics": metrics, "actions": dict(actions)})
        live = next_live
    return dict(totals), stages


def mix(a, b, odds):
    return {
        k: (odds[0] * a.get(k, Q()) + odds[1] * b.get(k, Q())) / sum(odds)
        for k in sorted(set(a) | set(b))
    }


def strings(values):
    return {k: str(v) for k, v in values.items()}


def study(initial, horizon):
    initial = reduce_odds(*initial)
    if sum(REGIMES[1]) != BASE or min(initial) <= 0:
        raise ArithmeticError("inconsistent prior")
    results = {}
    nets = {}
    for mode in MODES:
        (lo, ls), (hi, hs) = (replay(initial, h, mode, horizon) for h in range(2))
        mean = mix(lo, hi, initial)
        if mode == "future" and mean["net"] != optimal(initial, horizon).value:
            raise ArithmeticError("forward/backward mismatch")
        if mode == "forget" and mean["net"] != horizon * optimal(initial, 1).value:
            raise ArithmeticError("cross-tool leakage into forget control")
        stay, change = (lo, hi) if initial[0] > initial[1] else (hi, lo)
        nets[mode] = {
            k: v["net"]
            for k, v in (("stay", stay), ("change", change), ("mixture", mean))
        }
        stages = []
        for a, b in zip(ls, hs, strict=True):
            act = mix(a["actions"], b["actions"], initial)
            stages.append(
                {
                    "metrics": strings(mix(a["metrics"], b["metrics"], initial)),
                    "action_mass": [[k, str(v)] for k, v in act.items()],
                }
            )
        results[mode] = {
            "stay": strings(stay),
            "change": strings(change),
            "mixture": strings(mean),
            "stages": stages,
        }
    decision = optimal(initial, horizon)
    if any(nets[m]["mixture"] > decision.value for m in MODES):
        raise ArithmeticError("control exceeded optimum")
    return {
        "tools": horizon,
        "policies": results,
        "first_tool_commands": decision.plan[:3],
        "first_tool_immediate_loss": str(decision.immediate_loss),
        "first_tool_gain_over_best_immediate_tie": str(decision.forced_change_gain),
        "future_minus": {
            mode: {k: str(nets["future"][k] - v) for k, v in nets[mode].items()}
            for mode in MODES[1:]
        },
    }


def audit():
    return {
        "by_old_lambda": {
            str(old): [study(initial, n) for n in (1, 2, 3)]
            for old, initial in zip(p.RATES, ((7, 1), (1, 7)), strict=True)
        },
        "note": "Action triples are first, after zero, after one. -1 means stop. Stage masses average over 7:1 prior odds. Counts sum across stages. Unchanged posterior is evaluated before forgetting. Strict change excludes every immediate-optimal action tree, including ties. Immediate sacrifice is measured at the policy belief.",
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
