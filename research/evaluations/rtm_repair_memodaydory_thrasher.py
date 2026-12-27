"""THRASHER. Learn report dependence from verified pairs in one environment."""

import json
from fractions import Fraction as Q
from functools import cache
from itertools import pairwise, product
from math import comb

RATES = (1, 3, 5, 7)
LENGTHS = (0, 1, 2, 4, 8)
TYPES = ("lower", "independent", "upper")
BASES = ("independent", "prior", "oracle")
ACTIONS = ("agree", "reverse", "recheck")
DEN = 8 * 64
SCALE = 64 * DEN


def laws(e, s):
    """Joint error cells 00,01,10,11 in units of 1/64."""
    return tuple(
        (64 - 8 * (e + s) + t, 8 * s - t, 8 * e - t, t)
        for t in (8 * max(0, e + s - 8), e * s, 8 * min(e, s))
    )


def mix(tables, weights):
    return tuple(
        sum(w * x for w, x in zip(weights, col, strict=True))
        for col in zip(*tables, strict=True)
    )


@cache
def histories(e, s, n):
    """Multinomial masses given each type, with denominator 64**n."""
    tables = laws(e, s)
    out = []
    for a in range(n + 1):
        for b in range(n - a + 1):
            for c in range(n - a - b + 1):
                d = n - a - b - c
                mult = comb(n, a) * comb(n - a, b) * comb(n - a - b, c)
                weights = tuple(
                    mult * x**a * y**b * z**c * w**d for x, y, z, w in tables
                )
                if sum(weights):
                    out.append((weights, mix(tables, weights)))
    if any(sum(w[k] for w, _ in out) != 64**n for k in range(3)):
        raise ArithmeticError("incomplete history law")
    return tuple(out)


def reports(q, table, edit):
    """Rows for S=0,1, columns R=0,1. A common positive scale cancels."""
    i = 2 * edit
    return (
        ((8 - q) * table[i], q * table[3 - i]),
        ((8 - q) * table[i + 1], q * table[2 - i]),
    )


def choose(q, table):
    """One decision tuple per edit. Two entries mean purchase and use S."""
    out = []
    for edit in (0, 1):
        rows = reports(q, table, edit)
        no, yes = map(sum, zip(*rows, strict=True))
        gain = sum(map(max, rows)) - max(no, yes)
        if 64 * gain > no + yes:
            out.append(tuple(int(y > x) for x, y in rows))
        else:
            out.append((int(yes > no),))
    return tuple(out)


@cache
def score(q, law, policy):
    """Score on the actual type. Agreement and reversal count skip actions."""
    actions = [0, 0, 0]
    hits = 0
    for edit, answer in enumerate(policy):
        rows = reports(q, law, edit)
        read = len(answer) == 2
        actions[2 if read else int(answer[0] != edit)] += sum(map(sum, rows))
        hits += sum(row[answer[i if read else 0]] for i, row in enumerate(rows))
    if sum(actions) != DEN:
        raise ArithmeticError("invalid test mass")
    return 64 * hits - actions[2], *actions


def evaluate(q, e, s, n):
    tables = laws(e, s)
    scale = 64**n
    learned = [0] * 3
    actions = [0] * 3
    for weights, predictive in histories(e, s, n):
        # Equal type priors. Maximize with the weighted joint distribution,
        # then score the chosen rule separately under each actual type.
        policy = choose(q, predictive)
        for j, w in enumerate(weights):
            if w:
                value, x, y, z = score(q, tables[j], policy)
                learned[j] += w * value
                actions[0] += w * x
                actions[1] += w * y
                actions[2] += w * z
    fixed = choose(q, tables[1])
    prior = choose(q, mix(tables, (1, 1, 1)))
    types = {}
    for i, law in enumerate(tables):
        oracle = choose(q, law)
        values = {
            key: Q(score(q, law, rule)[0], SCALE)
            for key, rule in zip(BASES, (fixed, prior, oracle), strict=True)
        }
        values["learned"] = Q(learned[i], SCALE * scale)
        if values["learned"] > values["oracle"]:
            raise ArithmeticError("type-aware upper bound exceeded")
        types[TYPES[i]] = values
    mean = {k: sum(t[k] for t in types.values()) / 3 for k in (*BASES, "learned")}
    if not mean["independent"] <= mean["prior"] <= mean["learned"] <= mean["oracle"]:
        raise ArithmeticError("invalid prior-average ordering")
    return {
        "input": {"q": Q(q, 8), "e": Q(e, 8), "s": Q(s, 8), "n": n},
        "types": types,
        "mean": mean,
        "actions": {
            k: Q(x, 3 * DEN * scale) for k, x in zip(ACTIONS, actions, strict=True)
        },
    }


def changes(deltas):
    return {
        "better": sum(x > 0 for x in deltas),
        "equal": sum(x == 0 for x in deltas),
        "worse": sum(x < 0 for x in deltas),
        "min": min(deltas),
        "max": max(deltas),
        "mean": sum(deltas) / len(deltas),
    }


def summary(rows):
    return {
        "conditions": len(rows),
        "versus": {
            k: changes([r["mean"]["learned"] - r["mean"][k] for r in rows])
            for k in BASES
        },
        "typeVsIndependent": {
            k: changes(
                [r["types"][k]["learned"] - r["types"][k]["independent"] for r in rows]
            )
            for k in TYPES
        },
        "meanValue": {
            k: sum(r["mean"][k] for r in rows) / len(rows) for k in (*BASES, "learned")
        },
        "actions": {k: sum(r["actions"][k] for r in rows) / len(rows) for k in ACTIONS},
    }


def study():
    groups = {
        n: [evaluate(q, e, s, n) for q, e, s in product(range(1, 8), RATES, RATES)]
        for n in LENGTHS
    }
    rows = [r for group in groups.values() for r in group]
    growth = {}
    for n, m in pairwise(LENGTHS):
        growth[f"{n}_{m}"] = changes(
            [
                b["mean"]["learned"] - a["mean"]["learned"]
                for a, b in zip(groups[n], groups[m], strict=True)
            ]
        )
    examples = {}
    for baseline in BASES:
        diffs = [r["mean"]["learned"] - r["mean"][baseline] for r in rows]
        delta = min(diffs) if baseline == "oracle" else max(diffs)
        examples[baseline] = {"delta": delta, "case": rows[diffs.index(delta)]}
    for k in TYPES:
        diffs = [r["types"][k]["learned"] - r["types"][k]["independent"] for r in rows]
        if min(diffs) < 0:
            examples["loss_" + k] = {
                "delta": min(diffs),
                "case": rows[diffs.index(min(diffs))],
            }
    return {
        "summary": summary(rows),
        "byLength": {str(n): summary(group) for n, group in groups.items()},
        "growth": growth,
        "examples": examples,
        "note": "Deltas favor learning. Each condition weights the three true types equally. Type comparisons integrate histories drawn under that type alone. Agree and reverse skip the recheck. Recheck includes all purchased reports.",
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, separators=(",", ":")))
