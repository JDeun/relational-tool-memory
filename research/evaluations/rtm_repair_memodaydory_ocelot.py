"""OCELOT. Correct one observation without fabricating the new policy's history."""

import json
import sys
from fractions import Fraction
from itertools import product
from math import prod
from pathlib import Path

STATES = tuple(product((-1, 1), repeat=3))
QUESTIONS = ("A", "B", "AB")
REPLAYS = ("same", "changed_action", "premature_stop", "missing_future")


def paths(node, tape=()):
    """Branch only on the next outcome of the actual measurement."""
    if node is None:
        yield tape
        return
    if len(tape) == 5 or not isinstance(node, list) or len(node) != 3:
        raise ValueError("expected a binary plan of depth at most five")
    action, low, high = node
    if type(action) is not int or action not in range(4):
        raise ValueError("invalid measurement")
    yield from paths(low, (*tape, (action, -1)))
    yield from paths(high, (*tape, (action, 1)))


def replay(node, corrected):
    """Stop at the first action or horizon discrepancy. Never reuse another arm."""
    for arm, value in corrected:
        if node is None:
            return "premature_stop"
        if node[0] != arm:
            return "changed_action"
        node = node[1 if value == -1 else 2]
    return "same" if node is None else "missing_future"


def numerator(state, obs):
    a, b, s = state
    arm, sign = obs
    return 8 + sign * (6 * a + s, 5 * b - 2 * s, 6 * s, 4 * a * b + 3 * s)[arm]


def weights(tape):
    return tuple(prod(numerator(h, obs) for obs in tape) for h in STATES)


def swap(previous, old, new):
    """Only the first observation factor changes. Do not branch the policy."""
    if old[0] != new[0] or old[1] != -new[1]:
        raise ValueError("expected a sign flip on the same arm")
    changed = []
    for state, w in zip(STATES, previous, strict=True):
        other, remainder = divmod(w, numerator(state, old))
        if remainder:
            raise ArithmeticError("inconsistent prior factor")
        changed.append(other * numerator(state, new))
    return tuple(changed)


def posterior(w):
    return tuple(Fraction(x, sum(w)) for x in w)


def moments(p):
    return tuple(
        sum(prob * (a, b, a * b)[k] for (a, b, _), prob in zip(STATES, p, strict=True))
        for k in range(3)
    )


def answers(means):
    return tuple(1 if m > 0 else -1 for m in means)


def examine(tree, tape):
    old = tape[0]
    new = (old[0], -old[1])
    corrected = (new, *tape[1:])
    original = weights(tape)
    recomputed = weights(corrected)
    updated = swap(original, old, new)
    restored = swap(updated, new, old)
    repeated = swap(restored, old, new)
    for incremental, full in (
        (updated, recomputed),
        (restored, original),
        (repeated, recomputed),
    ):
        if incremental != full or posterior(incremental) != posterior(full):
            raise ArithmeticError("posterior mismatch")
        if answers(moments(posterior(incremental))) != answers(
            moments(posterior(full))
        ):
            raise ArithmeticError("decision mismatch")

    before = moments(posterior(original))
    edited = moments(posterior(updated))
    status = replay(tree, corrected)
    return {
        "actions": [arm for arm, _ in tape],
        "signs": [y for _, y in tape],
        "mass": str(Fraction(sum(original), len(STATES) * 16 ** len(tape))),
        "before": list(map(str, before)),
        "edited": list(map(str, edited)),
        "changed": [
            x != y for x, y in zip(answers(before), answers(edited), strict=True)
        ],
        "replay": status,
        "diverged": status != "same",
    }


def audit(tree):
    keys = ("all", "changed", *QUESTIONS, "diverged", *REPLAYS)
    counts = dict.fromkeys(keys, 0)
    mass = dict.fromkeys(keys, Fraction(0))
    rows = []
    for tape in paths(tree):
        if not tape:
            continue
        row = examine(tree, tape)
        rows.append(row)
        events = ["all", row["replay"]]
        if row["diverged"]:
            events.append("diverged")
        if any(row["changed"]):
            events.append("changed")
        events.extend(
            q for q, flag in zip(QUESTIONS, row["changed"], strict=True) if flag
        )
        for event in events:
            counts[event] += 1
            mass[event] += Fraction(row["mass"])
    if (
        mass["all"] != int(tree is not None)
        or sum(mass[s] for s in REPLAYS) != mass["all"]
    ):
        raise ArithmeticError("terminal probability mismatch")
    weighted = (2 * mass["A"] + mass["B"] + 5 * mass["AB"]) / 8
    return {
        "paths": rows,
        "counts": counts,
        "mass": {k: str(x) for k, x in mass.items()},
        "query_change_mass": str(weighted),
        "checks": 3 * len(rows),
    }


def evaluate(lynx):
    return {
        "costs": {
            key: audit(lynx["plans"][key]["optimal"]["tree"])
            for key in ("0", "4", "16")
        }
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            separators=(",", ":"),
        )
    )
