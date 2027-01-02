"""PUMA. Integrate fixed policies under changed measurement laws."""

import json
import sys
from fractions import Fraction as Q
from itertools import product
from math import prod
from pathlib import Path

LAWS = ("nominal", "reverse_all", "reverse_3", "weak_3", "coupled")
METHODS = ("optimal", "one", "source", "state", "fixed", "none")
STATES = tuple(product((-1, 1), repeat=3))
TARGETS = ("A", "B", "AB", "S")


def paths(tree, prefix=()):
    """Only traverse choices present in the supplied tree, in report order."""
    if tree is None:
        yield prefix
        return
    if not isinstance(tree, list) or len(tree) != 3 or len(prefix) >= 5:
        raise ValueError("expected at most five binary measurements")
    arm, minus, plus = tree
    if type(arm) is not int or arm not in range(4):
        raise ValueError("invalid arm")
    yield from paths(minus, (*prefix, (arm, -1)))
    yield from paths(plus, (*prefix, (arm, 1)))


def truth(state):
    a, b, s = state
    return a, b, a * b, s


def mass(path, state, law):
    """A leaf path has conditional probability mass / 16**len(path)."""
    if law not in LAWS:
        raise ValueError("unknown measurement law")
    a, b, s = state
    if law == "reverse_all":
        s = -s
    last = 4 * a * b + (3 * s if law != "reverse_3" else -3 * s)
    if law == "weak_3":
        last = 2 * a * b + 5 * s
    bias = (6 * a + s, 5 * b - 2 * s, 6 * s, last)
    return prod(8 + sign * bias[arm] for arm, sign in path)


def answers(path):
    """Compute posterior votes only under the assumed independent nominal law."""
    votes = [0] * len(TARGETS)
    for state in STATES:
        weight = mass(path, state, "nominal")
        for i, label in enumerate(truth(state)):
            votes[i] += label * weight
    return tuple(1 if value > 0 else -1 for value in votes)


def conditional(leaves, state, law, cost):
    size = 16**5
    mass_sum = reads = changes = 0
    correct = [0] * len(TARGETS)
    for path, decision in leaves:
        units = mass(path, state, law) * 16 ** (5 - len(path))
        mass_sum += units
        reads += units * len(path)
        changes += units * sum(
            path[i - 1][0] != path[i][0] for i in range(1, len(path))
        )
        for i, label in enumerate(truth(state)):
            correct[i] += units * (decision[i] == label)
    if mass_sum != size:
        raise ArithmeticError("incomplete path mass")
    out = {key: Q(n, size) for key, n in zip(TARGETS, correct, strict=True)}
    # Keep the source vote diagnostic separate from the downstream utility.
    out["hit"] = (2 * out["A"] + out["B"] + 5 * out["AB"]) / 8
    out["reads"] = Q(reads, size)
    out["switches"] = Q(changes, size)
    out["net"] = out["hit"] - (out["reads"] + cost * out["switches"]) / 128
    return out


def score(leaves, law, cost):
    rows = {}
    for state in STATES:
        a, b, s = state
        if law == "coupled" and s != a * b:
            continue
        key = "".join("+" if value > 0 else "-" for value in state)
        rows[key] = conditional(leaves, state, law, cost)
    mean = {k: sum(row[k] for row in rows.values()) / len(rows) for k in rows["+++"]}
    return {"mean": mean, "conditional": rows, "leaves": len(leaves)}


def evaluate(data):
    laws = {law: {} for law in LAWS}
    for key in ("0", "4", "16"):
        for table in laws.values():
            table[key] = {}
        for method in METHODS:
            plan = data["plans"][key][method]
            leaves = [(path, answers(path)) for path in paths(plan["tree"])]
            for law, table in laws.items():
                table[key][method] = score(leaves, law, int(key))
            if laws["nominal"][key][method]["mean"]["net"] != Q(plan["net"]):
                raise ArithmeticError(f"nominal net mismatch for {key} {method}")
    return {"laws": laws}


if __name__ == "__main__":
    result = evaluate(json.loads(Path(sys.argv[1]).read_text()))
    print(json.dumps(result, sort_keys=True, separators=(",", ":"), default=str))
