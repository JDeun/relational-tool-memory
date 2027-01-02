"""PANSY. Audit frozen VIOLET policies by summing full tapes and informative edits."""

import json
import sys
from fractions import Fraction as Q
from functools import cache
from itertools import product
from pathlib import Path

import rtm_repair_memodaydory_tulip as t

N = 6
DEN = 16 * 15**N * 32
METHODS = ("free", "independent", "early", "cover")
FEES = (0, 3, 12)


def weights(tape):
    """Numerators on 16 times 5**n_role times 3**n_wire."""
    return tuple(
        (4 - r * c)
        * 4 ** sum(2 * x - 1 == r for x in tape[0])
        * 2 ** sum(2 * y - 1 == c for y in tape[1])
        for r, c in t.LATENT
    )


def events(tape, w):
    """Joint mass of the ordered tape and each event, with common factor 32."""
    requests = []
    for axis in (0, 1):
        first = 2 * tape[axis][0] - 1
        requests.append(
            sum(
                m * (1 if signs[axis] == first else 8)
                for m, signs in zip(w, t.LATENT, strict=True)
            )
        )
    return (32 * sum(w) - sum(requests), *requests)


@cache
def policy(w):
    best = None
    for action in (0, 1, 2):
        for answers in product(t.SIGNS, repeat=1 + int(action != 0)):
            success = 0
            for m, signs in zip(w, t.LATENT, strict=True):
                i = int(action != 0 and signs[action - 1] > 0)
                if answers[i] == signs[0] * signs[1]:
                    success += m
            score = 20 * success - int(action != 0) * sum(w)
            if best is None or score > best[0]:
                best = score, [action, list(answers)]
    return best[1]


def changed(tape, axis):
    return tuple(
        (1 - row[0], *row[1:]) if i == axis else row for i, row in enumerate(tape)
    )


def tapes():
    for a, b in product(product((0, 1), repeat=N), repeat=2):
        tape = a, b
        w = weights(tape)
        # The corrected tape determines the target. Only the original tape
        # and signs determine the probability of receiving a request.
        expected = (policy(w), *(policy(weights(changed(tape, i))) for i in range(2)))
        yield tape, events(tape, w), expected


def audit(row, records, check):
    before = after = resume = 0
    for tape, masses, decisions in records:
        tree = row["trees"][f"{tape[0][0]}{tape[1][0]}"]
        pos, branches = t.walk(tree, tape, (1, 1), True)
        if check(tape, pos, None) != decisions[0]:
            raise ArithmeticError("unmodified decision disagrees")
        before += (sum(pos) - 2) * sum(masses)
        for axis, subtree in enumerate(branches):
            end, _ = t.walk(subtree, tape, pos, False)
            if check(tape, end, axis) != decisions[axis + 1]:
                raise ArithmeticError("revised decision disagrees")
            length = sum(end) - sum(pos)
            after += masses[axis + 1] * length
            resume += masses[axis + 1] * (length > 0)
    score = {
        "before": Q(before, DEN),
        "after": Q(after, DEN),
        "resume": Q(resume, DEN),
        "cost": Q(before + 2 * after + row["L"] * resume, DEN),
    }
    for field, value in score.items():
        if value != Q(row[field]):
            raise ArithmeticError(f"{row['method']} L={row['L']} {field} disagrees")
    return {"method": row["method"], "L": row["L"], **score}


def evaluate(data):
    grid = data["grid"]
    if len(grid) != N + 1 or any(len(row) != N + 1 for row in grid):
        raise ValueError("wrong grid size")
    plans = data["scenarios"]
    if sorted((row["L"], row["method"]) for row in plans) != sorted(
        product(FEES, METHODS)
    ):
        raise ValueError("expected twelve unique scenarios")
    records = list(tapes())
    mass = [sum(m[i] for _, m, _ in records) for i in range(3)]
    if sum(mass) != DEN:
        raise ArithmeticError("event mass not conserved")
    check = t.verifier(grid)
    return {
        "tapes_per_plan": len(records),
        "cases_per_plan": 3 * len(records),
        "event_mass": dict(
            zip(("none", "role", "wire"), (Q(x, DEN) for x in mass), strict=True)
        ),
        "scenarios": [audit(row, records, check) for row in plans],
        "decision_mismatches": 0,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(json.loads(Path(sys.argv[1]).read_text())),
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
    )
