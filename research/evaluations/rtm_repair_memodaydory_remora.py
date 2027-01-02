"""REMORA. Discover a conditional relation from shuffled, paid observations."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import combinations
from math import lcm
from random import Random

PAIRS = tuple(combinations(range(4), 2))
LENGTHS = (128, 2048)
SIZE = 512
SCALE = 20
COLUMNS = 9
METHODS = ("selected", "all", "unpaired", "context", "known")


def layout(j):
    """Slot contents, with 0=A, 1=B, 2 and 3 independent noise."""
    if j not in range(24):
        raise ValueError("batch outside registered range")
    order, pair = divmod(j, 6)
    a, b = PAIRS[pair]
    u, v = (k for k in range(4) if k not in (a, b))
    slots = [None] * 4
    slots[a], slots[b] = (1, 0) if order & 1 else (0, 1)
    slots[u], slots[v] = (3, 2) if order & 2 else (2, 3)
    return tuple(slots)


def sign(rng):
    return 1 if rng.getrandbits(1) else -1


def fidelity(rng):
    return 1 if rng.getrandbits(3) else -1


def receipt(rng, truth):
    action = sign(rng)
    hit = action * truth * fidelity(rng)
    return action * hit


def tool(rng, world):
    # Both true signs are marginally fair. Their product agrees with H 7/8.
    a = sign(rng)
    return a, a * world * fidelity(rng)


def features(rows, c, xa):
    """20 times xa * (1,c,six pair averages,unpaired mean)."""
    products = tuple(4 * sum(r[i] * r[j] for r in rows) for i, j in PAIRS)
    unpaired = sum(map(sum, rows))
    return tuple(xa * v for v in (SCALE, SCALE * c, *products, unpaired))


def example(rng, slots, training):
    c = sign(rng)
    world = c * fidelity(rng)
    rows = []
    for _ in range(5):
        a, b = tool(rng, world)
        obs = (
            receipt(rng, a),
            receipt(rng, b),
            receipt(rng, sign(rng)),
            receipt(rng, sign(rng)),
        )
        rows.append(tuple(obs[i] for i in slots))
    a, b = tool(rng, world)
    observation = receipt(rng, a)
    x = sign(rng)
    # Only the scorer sees xB. Selection, like fitting, uses a paid trial.
    return features(rows, c, x * observation), receipt(
        rng, x * b
    ) if training else x * b


def dataset(seed, slots, count, training):
    rng = Random(seed)
    return [example(rng, slots, training) for _ in range(count)]


def equations(rows):
    gram = [[0] * COLUMNS for _ in range(COLUMNS)]
    rhs = [0] * COLUMNS
    for x, y in rows:
        for i, xi in enumerate(x):
            rhs[i] += SCALE * xi * y
            row = gram[i]
            for j in range(i + 1):
                row[j] += xi * x[j]
    # The feature scale multiplies the entire normal equation, penalty included.
    for i in range(COLUMNS):
        gram[i][i] += SCALE**2
        for j in range(i):
            gram[j][i] = gram[i][j]
    return gram, rhs


def solve(system, cols):
    """Exact elimination. Ridge makes every principal block positive definite."""
    gram, rhs = system
    a = [[Q(gram[i][j]) for j in cols] + [Q(rhs[i])] for i in cols]
    for k, row in enumerate(a):
        pivot = row[k]
        if pivot <= 0:
            raise ArithmeticError("expected a positive pivot")
        row[:] = [v / pivot for v in row]
        for i, other in enumerate(a):
            if i != k and other[k]:
                factor = other[k]
                other[:] = [v - factor * w for v, w in zip(other, row, strict=True)]
    return tuple(row[-1] for row in a)


def fit(system, cols):
    # Clear positive denominators once. Decisions use integer arithmetic.
    weights = solve(system, cols)
    denom = lcm(*(w.denominator for w in weights))
    return tuple((i, int(w * denom)) for i, w in zip(cols, weights, strict=True))


def predict(model, x):
    return 1 if sum(w * x[i] for i, w in model) >= 0 else -1


def select(system, validation):
    models = [fit(system, (0, 1, k + 2)) for k in range(6)]
    hits = [sum(predict(model, x) == y for x, y in validation) for model in models]
    # PAIRS is lexicographic. The first max wins without consulting the layout.
    choice = hits.index(max(hits))
    controls = {
        "selected": models[choice],
        "all": fit(system, tuple(range(8))),
        "unpaired": fit(system, (0, 1, 8)),
        "context": fit(system, (0, 1)),
    }
    return choice, hits, controls, models


def score(models, test):
    correct = {
        name: [predict(model, x) == y for x, y in test]
        for name, model in models.items()
    }
    chosen = correct["selected"]
    out = {}
    for name, flags in correct.items():
        fixed = sum(a and not b for a, b in zip(chosen, flags, strict=True))
        lost = sum(b and not a for a, b in zip(chosen, flags, strict=True))
        if sum(chosen) - sum(flags) != fixed - lost:
            raise ArithmeticError("unpaired comparison")
        out[name] = (sum(flags), fixed, lost)
    return out


def batch(j, seeds):
    slots = layout(j)
    history = dataset(seeds[0], slots, max(LENGTHS), True)
    validation = dataset(seeds[1], slots, SIZE, True)
    frozen = {n: select(equations(history[:n]), validation) for n in LENGTHS}
    truth = PAIRS.index(tuple(sorted((slots.index(0), slots.index(1)))))
    test = dataset(seeds[2], slots, SIZE, False)
    rows = {}
    for n, (choice, hits, models, candidates) in frozen.items():
        models["known"] = candidates[truth]
        rows[n] = {
            "choice": choice,
            "truth": truth,
            "validation": hits,
            "scores": score(models, test),
        }
    return rows


def loo(values, size):
    """Omit each entire layout with all its events, keeping numerator units."""
    total = sum(values)
    reduced = [total - v for v in values]
    return {
        "min": min(reduced),
        "max": max(reduced),
        "denominator": (len(values) - 1) * size,
        "positive": sum(r > 0 for r in reduced),
        "zero": reduced.count(0),
    }


def summary(rows):
    discovered = [int(row["choice"] == row["truth"]) for row in rows]
    methods = {}
    for name in METHODS:
        values = [row["scores"][name] for row in rows]
        hits, fixed, lost = zip(*values, strict=True)
        diff = [f - l for f, l in zip(fixed, lost, strict=True)]
        methods[name] = {
            "hits": sum(hits),
            "fixed": sum(fixed),
            "lost": sum(lost),
            "loo_hits": loo(hits, SIZE),
            "loo_selected_minus_method": loo(diff, SIZE),
        }
    return {
        "discovered": sum(discovered),
        "loo_discovered": loo(discovered, 1),
        "ties": sum(
            row["validation"].count(max(row["validation"])) > 1 for row in rows
        ),
        "methods": methods,
        "chosen_pair_index": [row["choice"] for row in rows],
        "test_events": len(rows) * SIZE,
    }


def audit():
    seeds = [tuple(2206001 + 10 * j + i for i in range(3)) for j in range(24)]
    if len({s for group in seeds for s in group}) != 72:
        raise ArithmeticError("seed collision")
    layouts = [layout(j) for j in range(24)]
    counts = Counter(tuple(sorted((p.index(0), p.index(1)))) for p in layouts)
    if len(set(layouts)) != 24 or counts != Counter({pair: 4 for pair in PAIRS}):
        raise ArithmeticError("unbalanced slot design")
    results = [batch(j, group) for j, group in enumerate(seeds)]
    return {
        "seed_count": 72,
        "pairs": PAIRS,
        "truth_pair_index": [r[LENGTHS[0]]["truth"] for r in results],
        "checks_before_decision": 21,
        "extra_receipts_for_training_or_selection": 1,
        "lengths": {str(n): summary([r[n] for r in results]) for n in LENGTHS},
    }


if __name__ == "__main__":
    print(json.dumps(audit(), sort_keys=True, separators=(",", ":")))
