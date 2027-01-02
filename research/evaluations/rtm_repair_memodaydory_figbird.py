"""FIGBIRD. Switching between two existing answers with and without new evidence."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from functools import cache
from itertools import product

import rtm_repair_memodaydory_spinebill as s

ERRORS = (Q(1, 4), Q(3, 8), Q(1, 2))
LAWS = ("symmetric", "constant", "difference", "product")


def posterior(prior, u, v, reply):
    """Split expected signed outcome mass from the probability of this reply."""
    prob = (1 + reply * s.RELIABILITY * prior) / 2 if reply else Q(1)
    return prob, s.signed_mass(prior, u, v, reply) / prob


def hit(m, answer):
    return (1 + answer * m) / 2


@cache
def additional(m, disagree, error):
    """Extra signal conditional on the true target, independent of everything else.

    The original two answers remain fixed. Only a disagreement gives
    the selector both signs. The response is hidden until after purchase.
    """
    ref = s.sign(m)
    base = hit(m, ref)
    if not disagree:
        return base, 0, Q(0), Q(0)
    reliability = 1 - 2 * error
    checked = switched = Q(0)
    for z in s.SIGNS:
        mass = (1 + z * m * reliability) / 2
        updated = (m + z * reliability) / (2 * mass)
        choice = s.sign(updated)
        checked += mass * hit(updated, choice)
        switched += mass * (choice != ref)
    value = checked - base
    assert value == max(Q(0), reliability - abs(m)) / 2
    if value > s.COST:
        return checked, 1, switched, value
    return base, 0, Q(0), value


def branches(truth, estimate, u, v):
    """One reference action, one realized response, separate answer scores."""
    policy = s.decide(truth, u, v)
    for reply, _ in policy:
        prob, m = posterior(truth, u, v, reply)
        _, other = posterior(estimate, u, v, reply)
        yield prob, m, s.sign(other), bool(reply)


def normalize(row, keys):
    mass = row["mass"]
    conditional = {k: (row[k] / mass if mass else None) for k in keys if k != "mass"}
    return {"mass": mass, **conditional}


def evaluate(law):
    totals = {k: defaultdict(Q) for k in ("all", "disagree", "tie", "tie_disagree")}
    extras = {str(e): defaultdict(Q) for e in ERRORS}
    pair_mass = defaultdict(Q)
    pair_signed = defaultdict(Q)
    uniform = Q(1, 2**5 * len(s.MEANS) ** 2)
    for history in product(s.SIGNS, repeat=5):
        estimate = Q(sum(history), 8)
        truth = estimate if law == "symmetric" else s.source(history, Q(1, 4), law)
        for u, v in product(s.MEANS, repeat=2):
            for prob, m, alternative, paid in branches(truth, estimate, u, v):
                w = uniform * prob
                ref = s.sign(m)
                different = alternative != ref
                best = hit(m, ref)
                other = hit(m, alternative)
                reverse = hit(m, -ref)
                assert best - reverse == abs(m)
                assert best - other == abs(m) * different
                pair_mass[ref, alternative] += w
                pair_signed[ref, alternative] += w * m
                # The selector that sees the outcome is deliberately
                # unattainable. Agreement still offers only one sign.
                leaked = Q(1) if different else best
                for name, active in (
                    ("all", True),
                    ("disagree", different),
                    ("tie", m == 0),
                    ("tie_disagree", m == 0 and different),
                ):
                    if not active:
                        continue
                    t = totals[name]
                    t["mass"] += w
                    t["primary_buy"] += w * paid
                    t["reference"] += w * best
                    t["symmetric"] += w * other
                    t["gap"] += w * (best - other)
                    t["forced_flip_loss"] += w * (best - reverse)
                    t["mean_abs"] += w * abs(m)
                    t["leaked_ceiling"] += w * leaked
                for e in ERRORS:
                    after, buy, swap, value = additional(m, different, e)
                    assert best <= after <= leaked and after - buy * s.COST >= best
                    x = extras[str(e)]
                    x["buy"] += w * buy
                    x["switch"] += w * swap
                    x["success"] += w * after
                    x["free_value"] += w * value
    all_rows = totals["all"]
    assert all_rows["mass"] == 1
    # Optimizing with only the ordered pair visible reaches the same
    # accuracy as retaining the reference in every observation cell.
    pair_only = sum(
        (mass + max(a * pair_signed[a, b], b * pair_signed[a, b])) / 2
        for (a, b), mass in pair_mass.items()
    )
    assert pair_only == all_rows["reference"]
    common = s.COST * all_rows["primary_buy"]
    for x in extras.values():
        x["extra_cost"] = s.COST * x["buy"]
        x["net"] = x["success"] - common - x["extra_cost"]
        x["net_gain"] = x["net"] - (pair_only - common)
    return {
        "groups": {k: normalize(v, all_rows) for k, v in totals.items()},
        "pair_only": pair_only,
        "primary_cost": common,
        "reference_net": pair_only - common,
        "extra": extras,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {law: evaluate(law) for law in LAWS},
            default=str,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
