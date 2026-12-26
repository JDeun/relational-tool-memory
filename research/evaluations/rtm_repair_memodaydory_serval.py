"""SERVAL. Check fixed mixed decisions and their two-wiring guarantee."""

import json
import sys
from fractions import Fraction as Q
from functools import cache
from itertools import product
from math import prod
from pathlib import Path

STATES = tuple(product((-1, 1), repeat=3))
SCOPES = {
    "nominal": ("nominal0", "nominal1"),
    "reverse": ("reverse0", "reverse1"),
    "outside": ("outside",),
}
FIXED = ("left", "right", "half")


def sensors(state, law):
    a, b, s = state
    if law == "outside":
        return 5 * a - 2 * s, 5 * b + 2 * s, 4 * s, 3 * a * b + 4 * s, 0
    if law in ("nominal0", "reverse0"):
        return (
            6 * a + s,
            6 * b - s,
            7 * s,
            2 * a * b + 5 * s,
            -6 if law == "nominal0" else 6,
        )
    if law in ("nominal1", "reverse1"):
        return (
            3 * a - 4 * s,
            3 * b + 4 * s,
            7 * s,
            6 * a * b - s,
            6 if law == "nominal1" else -6,
        )
    raise ValueError("unknown wiring")


def paths(tree, allow, path=()):
    if not isinstance(tree, list) or not tree:
        raise ValueError("invalid node")
    if tree[0] is None:
        if len(tree) != 4 or any(
            type(y) is not int or y not in (-1, 1) for y in tree[1:]
        ):
            raise ValueError("invalid terminal answers")
        yield path, tree[1:]
        return
    k = tree[0]
    if (
        len(path) >= 5
        or len(tree) != 3
        or type(k) is not int
        or k not in range(5 if allow else 4)
    ):
        raise ValueError("invalid measurement")
    yield from paths(tree[1], allow, (*path, (k, -1)))
    yield from paths(tree[2], allow, (*path, (k, 1)))


def integrate(leaves, law, cost):
    """Exhaustively score published actions and terminal labels, including ties."""
    totals = {key: 0 for key in ("A", "B", "AB", "reads", "switches", "tests")}
    for state in STATES:
        a, b, _ = state
        bias = sensors(state, law)
        mass = 0
        for path, labels in leaves:
            units = 16 ** (5 - len(path)) * prod(8 + sign * bias[k] for k, sign in path)
            mass += units
            totals["A"] += units * (labels[0] == a)
            totals["B"] += units * (labels[1] == b)
            totals["AB"] += units * (labels[2] == a * b)
            totals["reads"] += units * len(path)
            totals["tests"] += units * sum(k == 4 for k, _ in path)
            totals["switches"] += units * sum(
                path[i][0] != path[i - 1][0] for i in range(1, len(path))
            )
        if mass != 16**5:
            raise ArithmeticError("missing conditional probability")
    row = {key: Q(value, len(STATES) * 16**5) for key, value in totals.items()}
    row["hit"] = (row["A"] + 2 * row["B"] + 5 * row["AB"]) / 8
    row["net"] = row["hit"] - (row["reads"] + cost * row["switches"]) / 128
    return row


def upper_bound(t, cost, allow, budget=5):
    """Bellman value only. All leaf and action rewards share 128*8*q*16**budget units."""
    if not 0 <= t <= 1:
        raise ValueError("invalid wiring probability")
    p, q = t.numerator, t.denominator
    start = (q - p,) * 8 + (p,) * 8
    channels = [sensors(state, law) for law in SCOPES["nominal"] for state in STATES]
    arms = tuple(zip(*channels, strict=True))[: 5 if allow else 4]
    positive = tuple(
        tuple(i for i, (a, b, _) in enumerate(STATES * 2) if y(a, b) > 0)
        for y in (lambda a, b: a, lambda a, b: b, lambda a, b: a * b)
    )

    @cache
    def value(mass, previous, remaining):
        size = sum(mass)
        wins = [sum(mass[i] for i in indices) for indices in positive]
        best = sum(w * max(n, size - n) for w, n in zip((1, 2, 5), wins, strict=True))
        scale = 16**remaining
        best *= 16 * scale
        if remaining:
            for k, arm in enumerate(arms):
                fee = 1 + cost * (previous >= 0 and previous != k)
                candidate = -fee * size * scale
                for sign in (-1, 1):
                    child = tuple(
                        n * (8 + sign * d) for n, d in zip(mass, arm, strict=True)
                    )
                    candidate += value(child, k, remaining - 1)
                best = max(best, candidate)
        return best

    upper = Q(value(start, -1, budget), 128 * 8 * q * 16**budget)
    value.cache_clear()
    return upper


def mixture(parts, cost, allow, t, bound):
    if not parts:
        raise ValueError("empty plan")
    weights = [Q(part["weight"]) for part in parts]
    if sum(weights) != 1 or min(weights) < 0:
        raise ValueError("invalid mixture weights")
    rows = {}
    counts = []
    for part, w in zip(parts, weights, strict=True):
        leaves = list(paths(part["tree"], allow))
        counts.append(len(leaves))
        for scope in SCOPES.values():
            for law in scope:
                metrics = integrate(leaves, law, cost)
                dest = rows.setdefault(law, {})
                for name, val in metrics.items():
                    dest[name] = dest.get(name, 0) + w * val
                if law in SCOPES["nominal"] and metrics["net"] != Q(
                    part["values"][int(law[-1])]
                ):
                    raise ArithmeticError("incorrect component value")
        v0, v1 = map(Q, part["values"])
        if (1 - t) * v0 + t * v1 > bound:
            raise ArithmeticError("plan above the dual bound")
    return {**rows, "leaves": counts}


def audit(case, cost, allow):
    if case["cost"] != cost or case["allow"] is not allow:
        raise ValueError("case mismatch")
    t = Q(case["prior"])
    bound = upper_bound(t, cost, allow)
    if bound != Q(case["upper"]):
        raise ArithmeticError("incorrect upper bound")
    methods = {
        key: mixture(case["methods"][key], cost, allow, t, bound)
        for key in (*FIXED, "robust")
    }
    comparisons = {}
    for scope, laws in SCOPES.items():
        worst = {
            key: min(group[law]["net"] for law in laws)
            for key, group in methods.items()
        }
        comparisons[scope] = {
            **worst,
            "margin": worst["robust"] - max(worst[k] for k in FIXED),
        }
    if comparisons["nominal"]["robust"] != bound:
        raise ArithmeticError("the fixed mixture misses its upper bound")
    return {"upper": bound, "methods": methods, "comparisons": comparisons}


def evaluate(data):
    cases = {}
    gains = {}
    for cost in (0, 4):
        for prefix in ("off", "on"):
            name = prefix + str(cost)
            cases[name] = audit(data["cases"][name], cost, prefix == "on")
        on, off = (cases[k + str(cost)]["comparisons"] for k in ("on", "off"))
        gains[str(cost)] = {
            scope: on[scope]["robust"] - off[scope]["robust"] for scope in SCOPES
        }
    return {"cases": cases, "allow_minus_off": gains}


if __name__ == "__main__":
    result = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), default=str))
