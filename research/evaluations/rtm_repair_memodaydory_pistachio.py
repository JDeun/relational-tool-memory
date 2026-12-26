"""PISTACHIO. Score frozen CHESTNUT decisions under the actual current device."""

import json
import sys
from fractions import Fraction
from pathlib import Path

import rtm_repair_memodaydory_almond as a

# Two calibration D bits and the prediction experiment, then 16 equally
# weighted slots for each scenario. All accumulation is integer arithmetic.
SCALE = 32**2 * a.SCALE * 16


def weighted(rows):
    total = (0, 0, 0, 0)
    for weight, scores in rows:
        total = a.add(total, (weight * value for value in scores))
    return total


def prediction(policy, truth, calibration_flips):
    """Integrate X,Y,U,V,W and D. The posterior in the leaf is never consulted."""
    joint = calls = flip = 0
    for history, row in zip(a.HIST, policy, strict=True):
        action, stop, neg, pos, rev_neg, rev_pos = row
        if action not in a.ACTIONS or any(i not in range(4) for i in row[1:]):
            raise ValueError("invalid prediction row")
        if action == -1:
            neg, pos = rev_neg, rev_pos
        for answer, (x, y) in enumerate(a.PAIRS):
            mass = a.front(history, x, y)
            if action == 0:
                joint += mass * 32 * (answer == stop)
                continue
            plus = a.response(truth, (x, y, history[0] * x, action))
            joint += mass * ((32 - plus) * (answer == neg) + plus * (answer == pos))
            calls += mass * 32
            flip += mass * 32 * (action == -1)
    return calibration_flips * a.SCALE, joint, calls, flip


def integrate(tree, truth, remaining=2, flips=0):
    """Use the same current device for both calibration responses and prediction."""
    if remaining == 0:
        return prediction(tree["policy"], truth, flips)
    control = tuple(tree["a"])
    if control not in a.CONTROL:
        raise ValueError("invalid calibration control")
    plus = a.response(truth, control)
    flips += control[-1] == -1
    return weighted(
        (mass, integrate(child, truth, remaining - 1, flips))
        for mass, child in zip((32 - plus, plus), tree["children"], strict=True)
    )


def scenarios(old):
    r, b, c = old
    return {
        "same": {old: 16},
        "role": {(1 - r, b, c): 16},
        "bias": {(r, 1 - b, c): 16},
        "wire": {(r, b, 1 - c): 16},
        "all": {(1 - r, 1 - b, 1 - c): 16},
        "reset": {h: 2 for h in a.HYPS},
        "mix": {h: 1 + 8 * (h == old) for h in a.HYPS},
    }


def bundle(models, old):
    conditional = {
        name: {h: integrate(tree, h) for h in a.HYPS} for name, tree in models.items()
    }
    return {
        scenario: {
            name: weighted((weight, scores[h]) for h, weight in distribution.items())
            for name, scores in conditional.items()
        }
        for scenario, distribution in scenarios(old).items()
    }


def metrics(scores, denominator):
    calibration_flips, joint, calls, flip = scores
    if not (
        0 <= calibration_flips <= 2 * denominator
        and 0 <= joint <= denominator
        and 0 <= flip <= calls <= denominator
    ):
        raise ArithmeticError("inconsistent probability mass")
    return {
        "calibration_flips": str(Fraction(calibration_flips, denominator)),
        "joint": str(Fraction(joint, denominator)),
        "calls": str(Fraction(calls, denominator)),
        "flip": str(Fraction(flip, denominator)),
        "net": str(Fraction(64 * joint - calls, 64 * denominator)),
    }


def summarize(scores, count):
    return {
        scenario: {name: metrics(row, SCALE * count) for name, row in models.items()}
        for scenario, models in scores.items()
    }


def report(entries, assignments):
    entries = sorted(entries, key=lambda entry: entry["id"])
    if not entries or [entry["id"] for entry in entries] != list(
        range(len(assignments))
    ):
        raise ValueError("expected exactly one policy bundle per device assignment")
    names = entries[0]["models"].keys()
    if not names or any(entry["models"].keys() != names for entry in entries):
        raise ValueError("model names must match across bundles")
    rows = [
        bundle(entry["models"], old)
        for entry, old in zip(entries, assignments, strict=True)
    ]
    totals = {
        scenario: {
            name: weighted((1, row[scenario][name]) for row in rows) for name in names
        }
        for scenario in rows[0]
    }
    return {
        "aggregate": summarize(totals, len(rows)),
        "bundles": [
            {"id": index, "scores": summarize(row, 1)} for index, row in enumerate(rows)
        ],
    }


if __name__ == "__main__":
    from rtm_repair_memodaydory_acorn import assignments

    entries = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    print(json.dumps(report(entries, assignments()), sort_keys=True))
