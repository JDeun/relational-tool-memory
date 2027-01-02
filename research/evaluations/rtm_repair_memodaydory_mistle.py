"""MISTLE. Partial forgetting when the joint report law may be redrawn.

Only synthetic multinomial laws and decision/scoring primitives are shared
with THRASHER. No previous observations or computed results are read.
"""

import json
from fractions import Fraction as Q
from itertools import product

import rtm_repair_memodaydory_thrasher as t

RATES = range(5)
MAX_N = max(t.LENGTHS)
# Three equiprobable past types, four redraw units and three redraw types.
DEN = 36 * t.SCALE * 64**MAX_N


def shrink(weights, rate):
    """Unnormalized predictive type weights. A redraw can repeat the old type."""
    total = sum(weights)
    return tuple(3 * (4 - rate) * w + rate * total for w in weights)


def evaluate(q, e, s, n):
    """Return exact utility numerators indexed by actual then estimated rate."""
    tables = t.laws(e, s)
    keep = [0] * 5
    redraw = [0] * 5
    for weights, _ in t.histories(e, s, n):
        total = sum(weights)
        # Score each distinct response policy once for this history. The
        # actual redraw probability mixes the two scores only after fitting.
        scores = {}
        for estimate in RATES:
            policy = t.choose(q, t.mix(tables, shrink(weights, estimate)))
            if policy not in scores:
                values = tuple(t.score(q, law, policy)[0] for law in tables)
                scores[policy] = (
                    sum(w * v for w, v in zip(weights, values, strict=True)),
                    total * sum(values),
                )
            stay, fresh = scores[policy]
            keep[estimate] += stay
            redraw[estimate] += fresh
    scale = 64 ** (MAX_N - n)
    result = tuple(
        tuple((3 * (4 - r) * keep[k] + r * redraw[k]) * scale for k in RATES)
        for r in RATES
    )
    for r, row in enumerate(result):
        if row[r] != max(row):
            raise ArithmeticError("known redraw law did not optimize average utility")
        if row[4] != result[0][4] or (n == 0 and any(x != row[4] for x in row)):
            raise ArithmeticError("no-history policy depends on past types")
    return result


def comparison(deltas):
    return {
        "better": sum(x > 0 for x in deltas),
        "equal": sum(x == 0 for x in deltas),
        "worse": sum(x < 0 for x in deltas),
    }


def minimizers(values):
    least = min(values)
    return [k for k, x in enumerate(values) if x == least]


def describe(case):
    (q, e, s, n), values = case
    return {
        "q": Q(q, 8),
        "e": Q(e, 8),
        "s": Q(s, 8),
        "n": n,
        "net": [[Q(x, DEN) for x in row] for row in values],
    }


def summarize(cases):
    count = len(cases)
    unit = DEN * count
    matrix = []
    mean_losses = []
    for r in RATES:
        rows = [table[r] for _, table in cases]
        losses = [sum(row[r] - row[k] for row in rows) for k in RATES]
        mean_losses.append(losses)
        matrix.append(
            {
                "actual": Q(r, 4),
                "keepVsIgnore": comparison([row[0] - row[4] for row in rows]),
                "estimates": [
                    {
                        "estimate": Q(k, 4),
                        "meanNet": Q(sum(row[k] for row in rows), unit),
                        "meanLoss": Q(losses[k], unit),
                        "maxLoss": Q(max(row[r] - row[k] for row in rows), DEN),
                        "vsKeep": comparison([row[k] - row[0] for row in rows]),
                        "vsIgnore": comparison([row[k] - row[4] for row in rows]),
                        "vsKnown": comparison([row[k] - row[r] for row in rows]),
                    }
                    for k in RATES
                ],
            }
        )
    # Minimize the maximum across actual rates AFTER averaging settings.
    worst = [max(row[k] for row in mean_losses) for k in RATES]
    choices = minimizers(worst)
    local = [
        [max(row[r] - row[k] for r, row in enumerate(table)) for k in RATES]
        for _, table in cases
    ]
    results = []
    examples = {}
    for k in choices:
        excess = [v[k] - min(v) for v in local]
        regrets = [v[k] for v in local]
        results.append(
            {
                "estimate": Q(k, 4),
                "worstActual": [
                    Q(r, 4) for r in RATES if mean_losses[r][k] == worst[k]
                ],
                "optimalAtEveryRate": sum(x == 0 for x in regrets),
                "minimaxWithinCondition": sum(x == 0 for x in excess),
                "allOptimal": max(regrets) == 0,
                "allMinimax": max(excess) == 0,
                "maxLoss": Q(max(regrets), DEN),
                "maxExcessLocalRegret": Q(max(excess), DEN),
            }
        )
        for label, deltas in (("pointwise", regrets), ("localMinimax", excess)):
            if max(deltas):
                idx = deltas.index(max(deltas))
                table = cases[idx][1]
                examples[label + "_" + str(Q(k, 4))] = {
                    "estimate": Q(k, 4),
                    "loss": Q(max(deltas), DEN),
                    "localMinimizers": [Q(i, 4) for i in minimizers(local[idx])],
                    "worstActual": [
                        Q(r, 4)
                        for r, row in enumerate(table)
                        if row[r] - row[k] == regrets[idx]
                    ],
                    "case": describe(cases[idx]),
                }
    max_loss, i, r, k = max(
        (row[r] - x, i, r, k)
        for i, (_, table) in enumerate(cases)
        for r, row in enumerate(table)
        for k, x in enumerate(row)
    )
    examples["maxLoss"] = {
        "loss": Q(max_loss, DEN),
        "actual": Q(r, 4),
        "estimate": Q(k, 4),
        "case": describe(cases[i]),
    }
    return {
        "summary": {
            "conditions": count,
            "worstMeanRegret": [Q(x, unit) for x in worst],
            "minimaxRates": [Q(i, 4) for i in choices],
            "minimaxRegret": Q(min(worst), unit),
            "selected": results,
            "maxLoss": Q(max_loss, DEN),
        },
        "byActual": matrix,
        "examples": examples,
        "note": "Rows are actual rates and columns estimated rates, both 0,1/4,1/2,3/4,1. Keep uses 0 and ignore uses 1. A redraw samples uniformly with replacement. Loss compares to knowing the redraw rate, without seeing the current type. Local minimax optimizes each setting separately.",
    }


def study():
    grid = product(range(1, 8), t.RATES, t.RATES, t.LENGTHS)
    return summarize([(args, evaluate(*args)) for args in grid])


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
