"""SHEAVE: common-target permutations versus switching the requested bit."""

import json
from collections import Counter
from itertools import permutations, product


def transport(source, target, answer):
    return target[source.index(answer)]


def enumerate_triples():
    labels = range(3)
    rows = 0
    for maps in product(permutations(labels), repeat=3):
        for t in labels:
            truth = [p[t] for p in maps]
            for outputs in product(labels, repeat=3):
                for i, answer in enumerate(outputs):
                    internal_hit = answer == truth[i]
                    for dest, p in enumerate(maps):
                        fixed_hit = transport(maps[i], p, answer) == truth[dest]
                        if fixed_hit != internal_hit:
                            raise ArithmeticError((maps, t, i, outputs, dest))
                rows += 1
    return {"matchedTriples": rows, "transportChecks": 9 * rows}


def selection():
    inputs = list(product(range(2), repeat=2))
    scores = Counter()
    for encoder, decoder in product(product(range(2), repeat=4), repeat=2):
        correct = sum(
            decoder[2 * q + encoder[i]] == x[q]
            for i, x in enumerate(inputs)
            for q in (0, 1)
        )
        scores[correct] += 1
    # Same full input. Select the partial observation by request, compute a
    # conditional sum directly, or preserve the full two-bit representation.
    select = direct = both = 0
    for x, q in product(inputs, range(2)):
        target = x[q]
        partial = x[1] if q else x[0]
        select += partial == target
        direct += ((1 - q) * x[0] + q * x[1]) == target
        code = 2 * x[0] + x[1]
        both += ((code >> (1 - q)) & 1) == target
    return {
        "oneBitHitCounts": {str(k): v for k, v in sorted(scores.items())},
        "oneBitBest": max(scores),
        "selectBeforeEncoding": select,
        "conditionalDirect": direct,
        "twoBit": both,
        "questions": 8,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            {"permutations": enumerate_triples(), "selection": selection()},
            indent=2,
            sort_keys=True,
        )
    )
