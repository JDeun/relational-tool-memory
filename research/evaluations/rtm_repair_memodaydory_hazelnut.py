"""HAZELNUT. Exact linear dimensions for predictions under arbitrary device mixtures."""

import json
from fractions import Fraction
from itertools import combinations_with_replacement

import rtm_repair_memodaydory_almond as a


def rank(rows):
    """Reduce rows against a basis normalized at each leading nonzero column."""
    basis = {}
    for row in rows:
        values = list(map(Fraction, row))
        for j in range(len(values)):
            scale = values[j]
            if not scale:
                continue
            if j not in basis:
                basis[j] = [x / scale for x in values]
                break
            values = [x - scale * y for x, y in zip(values, basis[j], strict=True)]
    return len(basis)


def ranks(controls):
    # Both signs are included. Integer likelihood numerators differ from the
    # probabilities by a uniform nonzero factor for each observation count.
    constant = (1,) * len(a.HYPS)
    singles = [row for setting in controls for row in a.children(constant, setting)]
    pairs = [
        tuple(x * y for x, y in zip(left, right, strict=True))
        for left, right in combinations_with_replacement(singles, 2)
    ]
    return {
        "constant": rank([constant]),
        "one_response": rank([constant, *singles]),
        "two_responses": rank([constant, *singles, *pairs]),
    }


def normalize(weights):
    total = sum(weights)
    return tuple(Fraction(w, total) for w in weights)


def moments(weights):
    joint = list(zip(a.HYPS, normalize(weights), strict=True))
    return {
        "q": sum(p * r for (r, _, _), p in joint),
        "b": sum(p * b for (_, b, _), p in joint),
        "c0": sum(p * (1 - r) * c for (r, _, c), p in joint),
        "c1": sum(p * r * c for (r, _, c), p in joint),
    }


def positive(weights, setting):
    return Fraction(sum(a.children(weights, setting)[1]), 32 * sum(weights))


def counterexample():
    # c is an independent fair bit. The two mixtures tie b to r in opposite ways.
    left = tuple(int(r == b) for r, b, _ in a.HYPS)
    right = tuple(int(r != b) for r, b, _ in a.HYPS)
    first = (1, 1, 1, 1)  # Reveals information about b alone.
    second = (-1, 1, 1, 1)  # Depends on r as well.
    if moments(left) != moments(right) or any(
        positive(left, u) != positive(right, u) for u in a.CONTROL
    ):
        raise ArithmeticError("mixtures differ before the first observation")

    cases = []
    predictions = []
    for weights in (left, right):
        posterior = a.children(weights, first)[1]
        prediction = positive(posterior, second)
        predictions.append(prediction)
        cases.append(
            {
                "prior": list(map(str, normalize(weights))),
                "first_positive": str(positive(weights, first)),
                "posterior": list(map(str, normalize(posterior))),
                "next_positive": str(prediction),
            }
        )
    gap = abs(predictions[0] - predictions[1])
    if not gap:
        raise ArithmeticError("conditional predictions agree")
    return {
        "moments": {k: str(v) for k, v in moments(left).items()},
        "matching_controls": len(a.CONTROL),
        "first_setting": first,
        "observed": 1,
        "next_setting": second,
        "cases": cases,
        "gap": str(gap),
    }


if __name__ == "__main__":
    result = {
        "experiment": "HAZELNUT",
        "registration": "d8f6b46ea",
        "hypotheses": a.HYPS,
        "ranks": ranks(a.CONTROL),
        "counterexample": counterexample(),
    }
    print(json.dumps(result, sort_keys=True, indent=2))
