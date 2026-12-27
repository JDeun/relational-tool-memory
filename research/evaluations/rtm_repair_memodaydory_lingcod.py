"""LINGCOD. Break immediate ties without observing first-tool correctness.

The regime is drawn once. Conditional on it the second tool draws a new
wiring, so only the posterior probability of retaining the regime transfers.
"""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_needlejaw as j
import rtm_repair_memodaydory_pikeperch as p

FEES = (Q(1, 8), Q(1, 4))
KEEPS = (Q(1, 2), Q(3, 4), Q(7, 8), Q(15, 16))
RULES = ("ordered", "variance", "tv", "second")


def mix(old, keep):
    return keep * old + (1 - keep) * (1 - old)


def posterior(keep, stay, change):
    mass = keep * stay + (1 - keep) * change
    if not mass:
        raise ValueError("unreachable observation")
    return mass, keep * stay / mass


@cache
def receipt(lam, path):
    # A transcript includes only actually executed commands and replies.
    joint = j.kernel(lam, path)
    hits, _ = p.terminal(joint, 4)
    return sum(joint), hits


def immediate(tree, lam, fee):
    hits = calls = mass = Q()
    for path in j.leaves(tree):
        prob, correct = receipt(lam, path)
        mass += prob
        hits += correct
        calls += prob * len(path)
    if mass != 1:
        raise ArithmeticError("first-tool mass")
    return {"tree": tree, "hits": hits, "calls": calls, "net": hits - fee * calls}


@cache
def next_value(old, keep, fee):
    """Freeze the next tree, including answers, before scoring both regimes."""
    predictive = mix(old, keep)
    plan, _, value = p.optimize(p.prior(predictive), 4, fee, "adaptive")
    when_old = p.evaluate(plan, p.prior(old)).net(fee)
    when_new = p.evaluate(plan, p.prior(1 - old)).net(fee)
    if value != keep * when_old + (1 - keep) * when_new:
        raise ArithmeticError("conditional utility")
    return value


def information(row, old, keep, fee):
    mean = variance = second = Q()
    left, right = {}, {}
    for path in j.leaves(row["tree"]):
        stay = left[path] = receipt(old, path)[0]
        change = right[path] = receipt(1 - old, path)[0]
        prob, updated = posterior(keep, stay, change)
        if prob != receipt(mix(old, keep), path)[0]:
            raise ArithmeticError("predictive likelihood")
        mean += prob * updated
        variance += prob * (updated - keep) ** 2
        second += prob * next_value(old, updated, fee)
    if mean != keep or second < next_value(old, keep, fee):
        raise ArithmeticError("posterior martingale or value of information")
    return {
        **row,
        "variance": variance,
        "tv": j.distance(left, right),
        "second": second,
        "total": row["net"] + second,
    }


def select(rows, rule):
    if rule not in RULES:
        raise ValueError("unknown ordering")
    if rule == "ordered":
        eligible = rows
    else:
        best = max(r[rule] for r in rows)
        eligible = [r for r in rows if r[rule] == best]
    chosen = min(eligible, key=lambda r: (r["calls"], r["tree"]))
    ceiling = max(r["second"] for r in rows)
    losses = [ceiling - r["second"] for r in eligible]
    return {
        "selected": chosen["tree"],
        "second": chosen["second"],
        "selected_loss": ceiling - chosen["second"],
        "eligible": [r["tree"] for r in eligible],
        "best_loss": min(losses),
        "worst_loss": max(losses),
        "all_lossless": max(losses) == 0,
        "some_lossless": min(losses) == 0,
        "lossy_count": sum(v > 0 for v in losses),
    }


def scenario(old, keep, fee):
    lam = mix(old, keep)
    plans = [immediate(tree, lam, fee) for tree in j.trees()]
    peak = max(r["net"] for r in plans)
    tied = [information(r, old, keep, fee) for r in plans if r["net"] == peak]
    if peak != next_value(old, keep, fee):
        raise ArithmeticError("tree enumeration and adaptive optimizer")
    return {
        "old": old,
        "keep": keep,
        "fee": fee,
        "predictive": lam,
        "first_net": peak,
        "first_optima": tied,
        "first_count": len(tied),
        "selection": {rule: select(tied, rule) for rule in RULES},
    }


def study():
    rows = [
        scenario(old, keep, fee) for old, keep, fee in product(p.RATES, KEEPS, FEES)
    ]
    summary = {}
    for rule in RULES:
        decisions = [row["selection"][rule] for row in rows]
        summary[rule] = {
            "all_lossless": sum(d["all_lossless"] for d in decisions),
            "some_lossless": sum(d["some_lossless"] for d in decisions),
            "selected_lossless": sum(d["selected_loss"] == 0 for d in decisions),
            "loss_depends_on_tie": sum(
                d["worst_loss"] > d["best_loss"] for d in decisions
            ),
            "largest_selected_loss": max(d["selected_loss"] for d in decisions),
            "largest_possible_loss": max(d["worst_loss"] for d in decisions),
        }
    return {
        "cases": rows,
        "summary": summary,
        "note": "Each rule first restricts to all immediate net optima. Ordered adds no restriction. Remaining ties use expected calls then lexicographic tree (stop=-1). Variance is the prior-predictive variance of the updated probability of staying. Losses use the best second-tool value among first-tool optima, without first-tool answer feedback.",
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(), sort_keys=True, allow_nan=False, separators=(",", ":"), default=str
        )
    )
