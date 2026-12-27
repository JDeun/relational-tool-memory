"""WAHOO. Conditional policy evaluation without a sampled probe or second question."""

import json
from fractions import Fraction as Q
from math import lcm
from typing import NamedTuple

import rtm_repair_memodaydory_amberjack as a
import torch

EXCLUDE = {"no_link": (1, 2, 3), "no_repeat": (4,), "no_intervention": (5, 6, 7)}
ARMS = ("active", *a.ACTIONS, "perfect", *EXCLUDE, "oracle")
FUTURE = a.types(a.CUBE)
ENVIRONMENTS = 24
TOOLS = 256


class Decision(NamedTuple):
    action: torch.Tensor
    first: torch.Tensor
    second: torch.Tensor  # response code x possible second question, per tool


class Value(NamedTuple):
    pair: Q
    net: Q


def restrict(utility, arm):
    """Optimize on the allowed set; keep AMBERJACK's action then positive tie order."""
    if arm in EXCLUDE:
        utility = utility.clone()
        utility[:, list(EXCLUDE[arm]), :] = torch.iinfo(utility.dtype).min
    return a.best(utility, arm)


def selected(joint, action, first):
    return joint[torch.arange(len(action)), action, (first < 0).long()]


def freeze(joint, x, utility, arm):
    """Plan all continuations from model weights, no sampled result or truth."""
    action, first = restrict(utility, arm)
    weights = selected(joint, action, first)
    keep = a.types(x) == first[:, None]
    votes = (weights * keep[:, None]) @ FUTURE.T
    return Decision(action, first, torch.where(votes >= 0, 1, -1))


def candidates(log, x, fit):
    stats = a.evidence(log, fit)
    joint = a.expand(stats, fit)
    utility = a.plan(joint, x)[0]
    policies = {
        arm: freeze(joint, x, utility, arm) for arm in ("active", *a.ACTIONS, *EXCLUDE)
    }
    # Only q changes. History likelihood has no intervention in it.
    perfect = a.expand(stats, (*fit[:2], 16, fit[3]))
    policies["perfect"] = freeze(perfect, x, a.plan(perfect, x)[0], "perfect")
    return policies


def integrate(truth, x, decision):
    """Numerator for pair hits summed over all four codes and eight late queries.

    Unsupported codes have zero mass. No information about whether the first
    answer was correct is supplied to the second decision.
    """
    action, first, second = decision
    actual = selected(truth, action, first)
    eligible = actual * (a.types(x) == first[:, None])[:, None]
    right = second[:, :, :, None] == FUTURE[None, None]
    return (right * eligible[:, :, None, :]).sum((1, 2, 3))


def evaluate(policies, log, x, rates):
    """The true law is available only here. Normalize separately for each history."""
    truth = a.expand(a.evidence(log, rates), rates)
    optimal = a.plan(truth, x, True)[0]
    oracle = freeze(truth, x, optimal, "oracle")
    bound = optimal.flatten(1).amax(1)
    mass = truth[:, 0, 0].sum((1, 2))
    if not (mass > 0).all():
        raise ArithmeticError("zero probability evaluation history")
    # Exact uniform mean over tools. Avoid repeated Fraction additions by
    # lifting the different posterior denominators to one common integer.
    normalizers = mass.tolist()
    common = lcm(*normalizers)
    scales = [common // m for m in normalizers]
    values = {}
    for arm, d in {**policies, "oracle": oracle}.items():
        hits = integrate(truth, x, d)
        cost = a.COST[d.action]
        # mass <= 6*2**48. Even 32*8*mass fits signed int64.
        scaled = 32 * hits - cost * mass
        if (scaled > bound).any() or (
            arm == "oracle" and not torch.equal(scaled, bound)
        ):
            raise ArithmeticError("integrated utility disagrees with the Bayes bound")
        numerator = sum(v * s for v, s in zip(hits.tolist(), scales, strict=True))
        pair = Q(numerator, 8 * common * len(x))
        values[arm] = Value(pair, pair - Q(int(cost.sum()), 256 * len(x)))
    return values


def environment(seeds, rates, n):
    fit = a.calibrate(seeds["cal"], a.BASIC)
    device = a.Device(rates, seeds, n)
    # Consume only the observable history and first question. Neither role nor
    # sampled hidden swaps, second query or device noise enter the evaluation.
    log, x = device.ledger, device.first
    del device
    policies = candidates(log, x, fit)
    return fit, evaluate(policies, log, x, rates)


def difference(deltas):
    n = len(deltas)
    total = sum(deltas)
    return {
        "delta": float(total / n),
        "loo_min": float((total - max(deltas)) / (n - 1)),
        "wins": sum(d > 0 for d in deltas),
        "ties": deltas.count(0),
        "losses": sum(d < 0 for d in deltas),
        "strict": total > 0,
        "strict_loo": total > max(deltas),
    }


def summarize(rows):
    summary = {}
    for arm in ARMS:
        out = {}
        for k in Value._fields:
            estimates = [getattr(r[arm], k) for r in rows]
            deltas = [
                getattr(r["active"], k) - v
                for r, v in zip(rows, estimates, strict=True)
            ]
            out[k] = {"mean": float(sum(estimates) / len(rows)), **difference(deltas)}
        summary[arm] = out
    return summary


def report(groups, rates, n):
    results = [environment(seeds, rates, n) for seeds in groups]
    rows = [values for _, values in results]
    summary = summarize(rows)
    return {
        "true_rates16": rates,
        "summary": summary,
        "net_lower_when_removed": {
            arm: summary[arm]["net"]["strict"] for arm in EXCLUDE
        },
        "net_lower_when_removed_loo": {
            arm: summary[arm]["net"]["strict_loo"] for arm in EXCLUDE
        },
        "environments": [
            {
                "seeds": seeds,
                "calibrated16": fit,
                "expected": {
                    arm: {"pair": float(v.pair), "net": float(v.net)}
                    for arm, v in values.items()
                },
            }
            for seeds, (fit, values) in zip(groups, results, strict=True)
        ],
    }


def audit():
    seeds = a.wiring(2402001, 2 * ENVIRONMENTS)
    return {
        "tools_per_environment": TOOLS,
        "same": report(seeds[:ENVIRONMENTS], a.BASIC, TOOLS),
        "shift": report(seeds[ENVIRONMENTS:], a.SHIFT, TOOLS),
        "note": "Conditional expectations over responses and second questions, not observed hits. Deltas and wins favor active. Exact comparisons before decimal export. Oracle bounds expected net only.",
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(audit(), sort_keys=True, allow_nan=False, separators=(",", ":")))
