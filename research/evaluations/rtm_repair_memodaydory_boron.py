"""BORON. Minimal exact finite states before reliability or corrections are known.

The initial partition equates histories with identical outputs at every query.
After d refinements two histories agree exactly on all words of length <=d,
by induction on the first edit. A stable partition admits deterministic quotient
transitions and is sufficient for arbitrary words. Every split has a separating
word, so a smaller representation would identify distinguishable histories.
The independent subset check works because these edits are commuting involutions
on each fixed provenance, including the identity on a copied second report.
"""

import json
from fractions import Fraction as Q
from itertools import combinations, product

PI = Q(3, 4)
RATES = tuple(Q(i, 16) for i in (2, 4, 6))
SIGNS = (-1, 1)
ACTIONS = ("x1", "x2", "y1", "y2")
MODES = ("mean", "magnitude", "sign", "mean_cause")


def histories():
    return tuple(
        (d, *h)
        for d in (0, 1)
        for h in product(SIGNS, repeat=4)
        if not d or h[2] == h[3]
    )


def edit(h, action):
    a = ACTIONS.index(action) + 1
    out = list(h)
    if h[0] and action == "y2":
        return h
    out[a] *= -1
    if h[0] and action == "y1":
        out[4] = out[3]
    return tuple(out)


def posterior(h, r):
    d, x1, x2, y1, y2 = h
    if d and y1 != y2:
        raise ValueError("copy does not match its source")

    def prob(x, u, e):
        return 1 - e if x == u else e

    # Common normalizing factors for U and D cancel in all three ratios.
    weights = {}
    for u, v in product(SIGNS, repeat=2):
        prior = PI if u == v else 1 - PI
        x = prob(x1, u, Q(1, 8)) * prob(x2, u, Q(1, 4))
        y = prob(y1, v, r) * (1 if d else prob(y2, v, Q(1, 4)))
        weights[u, v] = prior * x * y
    total = sum(weights.values())
    return tuple(
        sum(w * z[i] for z, w in weights.items()) / total for i in range(2)
    ) + (sum(weights[s, s] for s in SIGNS) / total,)


def project(mean, cause, mode):
    if mode == "mean":
        return mean
    if mode == "magnitude":
        return abs(mean)
    if mode == "sign":
        return 1 if mean >= 0 else -1
    if mode == "mean_cause":
        return mean, cause
    raise ValueError("unknown query")


def partition(keys):
    ids = {}
    return tuple(ids.setdefault(k, len(ids)) for k in keys)


def refine(initial, steps):
    layers = [partition(initial)]
    while True:
        prev = layers[-1]
        nxt = partition(
            (prev[i], tuple(prev[j] for j in row)) for i, row in enumerate(steps)
        )
        if nxt == prev:
            return layers
        layers.append(nxt)


def run(i, word, steps):
    for a in word:
        i = steps[i][a]
    return i


def certificate(outputs, steps, layers):
    """Check every pair independently and emit one shortest witness per depth."""
    letters = range(len(ACTIONS))
    words = [w for n in range(len(ACTIONS) + 1) for w in combinations(letters, n)]
    reached = [[run(i, w, steps) for w in words] for i in range(len(outputs))]
    bounds = [0] * len(layers)
    witnesses = {}
    for i, j in combinations(range(len(outputs)), 2):
        split = next((k for k, x in enumerate(layers) if x[i] != x[j]), None)
        index = next(
            (
                k
                for k, (u, v) in enumerate(zip(reached[i], reached[j], strict=True))
                if outputs[u] != outputs[v]
            ),
            None,
        )
        if split != (None if index is None else len(words[index])):
            raise ArithmeticError("shortest witness disagrees with refinement")
        if split is None:
            continue
        bounds[split] += 1
        if str(split) not in witnesses:
            a, b = reached[i][index], reached[j][index]
            q = next(
                t
                for t, (x, y) in enumerate(zip(outputs[a], outputs[b], strict=True))
                if x != y
            )
            witnesses[str(split)] = {
                "pair": [i, j],
                "word": [ACTIONS[c] for c in words[index]],
                "after": [a, b],
                "r": RATES[q // 2],
                "q": q % 2,
                "values": [outputs[a][q], outputs[b][q]],
            }
    return bounds, witnesses


def summary(outputs, steps):
    layers = refine(outputs, steps)
    counts = [len(set(v)) for v in layers]
    classes = layers[-1]
    quotient = [None] * counts[-1]
    for i, label in enumerate(classes):
        row = tuple(classes[j] for j in steps[i])
        if quotient[label] not in (None, row):
            raise ArithmeticError("quotient not closed")
        quotient[label] = row
    split, witnesses = certificate(outputs, steps, layers)
    return {
        "counts": counts,
        "bits": [(n - 1).bit_length() for n in counts],
        "labels": layers,
        "quotient": quotient,
        "pairs_split": split,
        "witnesses": witnesses,
    }


def study():
    rows = histories()
    steps = [tuple(rows.index(edit(h, a)) for a in ACTIONS) for h in rows]
    for i, a, b in product(range(len(rows)), range(4), range(4)):
        if steps[steps[i][a]][a] != i or steps[steps[i][a]][b] != steps[steps[i][b]][a]:
            raise ArithmeticError("edits must be commuting involutions")
    stats = [[posterior(h, r) for r in RATES] for h in rows]
    result = {}
    for mode in MODES:
        outputs = [
            tuple(project(m, c, mode) for u, v, c in row for m in (u, v))
            for row in stats
        ]
        result[mode] = summary(outputs, steps)
    return {
        "pi": PI,
        "r": RATES,
        "histories": rows,
        "actions": ACTIONS,
        "modes": result,
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, allow_nan=False))
