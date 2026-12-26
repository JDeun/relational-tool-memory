"""ALMANAC. Permission for a second check is revealed after the first."""

import json
from fractions import Fraction
from math import comb

import rtm_repair_memodaydory_sundial as su

N = 8
GRID = tuple(Fraction(i, 16) for i in (0, 1, 2, 4, 8, 12, 14, 15, 16))
ACTIONS = ("stop", "Z", "E")
ZERO = (0, 1, 0)
NET = 3  # SUNDIAL columns are 2H, J, checks, 128 * net.


def add(a, b):
    return tuple(x + y for x, y in zip(a, b, strict=True))


def options(node, belief, truth=None):
    """Return (denied, granted) integer scores per initial action.

    Child scores already include the likelihood of the observed bit and
    the cost of reaching that path. Denial removes all further branches.
    """
    if truth is None:
        truth = belief

    def solve(child, granted):
        rows = su.plan(child if granted else (child[0], ()), belief)
        return tuple(
            sum(w * x for w, x in zip(truth, column, strict=True))
            for column in zip(*rows, strict=True)
        )

    stop = solve(node, False)
    pairs = [(stop, stop)]
    for left, right in node[1]:
        pairs.append(
            tuple(
                add(solve(left, granted), solve(right, granted))
                for granted in (False, True)
            )
        )
    # Append first-action masses in the same units as check counts.
    mass = sum(truth) * su.FUTURE_DEN
    result = []
    for action, pair in zip(ACTIONS, pairs, strict=True):
        first = tuple(mass if a == action else 0 for a in ACTIONS)
        result.append(tuple(row + first for row in pair))
    return result


def mix(denied, granted, q):
    """Keep q.denominator as a common factor until final reporting."""
    a, b = q.denominator - q.numerator, q.numerator
    return tuple(a * x + b * y for x, y in zip(denied, granted, strict=True))


def choose(rows):
    """Stable maximum in stop, Z, E order."""
    return max(range(len(rows)), key=lambda i: rows[i][NET])


def policies(pairs, q):
    denied, granted = zip(*pairs, strict=True)
    best0, best1 = choose(denied), choose(granted)
    actual = [mix(*pair, q) for pair in pairs]
    return {
        "full": actual[choose(actual)],
        "first0": actual[best0],
        "first1": actual[best1],
        "announced": mix(denied[best0], granted[best1], q),
    }


def summarize(scores, denominator):
    result = su.summarize(scores[:4], denominator)
    if sum(scores[4:]) != denominator:
        raise ArithmeticError("initial action mass mismatch")
    result["first"] = {
        name: str(Fraction(value, denominator))
        for name, value in zip(ACTIONS, scores[4:], strict=True)
    }
    return result


def evaluate(kind, histories):
    node = su.tree(kind)
    # The zero policy ignores the history. Score its fixed decisions once
    # under the true joint masses summed over all possible histories.
    prior = tuple(map(sum, zip(*histories, strict=True)))
    fixed = options(node, ZERO)
    scored = options(node, ZERO, prior)
    totals = {}
    for q in GRID:
        action = choose([mix(*pair, q) for pair in fixed])
        totals[q] = {"zero": mix(*scored[action], q)}
    for weights in histories:
        pairs = options(node, weights)
        for q, row in totals.items():
            for name, scores in policies(pairs, q).items():
                row[name] = add(row.get(name, (0,) * 7), scores)

    for q, row in totals.items():
        denominator = sum(prior) * su.FUTURE_DEN * q.denominator
        net = {name: values[NET] for name, values in row.items()}
        if net["announced"] < net["full"] or any(
            net["full"] < net[name] for name in ("zero", "first0", "first1")
        ):
            raise ArithmeticError("inconsistent information ordering")
        if q in (0, 1) and not (row["full"] == row[f"first{q}"] == row["announced"]):
            raise ArithmeticError("endpoint policy mismatch")
        yield {
            "kind": kind,
            "q": str(q),
            "full_minus_zero": str(
                Fraction(net["full"] - net["zero"], 128 * denominator)
            ),
            "announced_minus_full": str(
                Fraction(net["announced"] - net["full"], 128 * denominator)
            ),
            **{name: summarize(scores, denominator) for name, scores in row.items()},
        }


def study():
    masses = [entry["masses"] for entry in su.past_bins()]
    histories = list(su.posteriors(N, masses))
    if len(histories) != comb(N + 5, 5) or any(
        sum(column) != su.PAST_DEN**N for column in zip(*histories, strict=True)
    ):
        raise ArithmeticError("history mass mismatch")
    return {
        "study": "ALMANAC",
        "n": N,
        "histograms": len(histories),
        "rows": [row for kind in su.KINDS for row in evaluate(kind, histories)],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, indent=2))
