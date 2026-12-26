"""TULIP. Enumerate complete tapes to audit a frozen pre/post-correction tree."""

import json
import sys
from fractions import Fraction as Q
from functools import cache
from itertools import product
from pathlib import Path

SIGNS = (-1, 1)
LATENT = tuple(product(SIGNS, repeat=2))
WIDTH = 8


def weights(tape):
    """Integer mass of this *ordered* tape and each hidden sign pair."""
    return tuple(
        (2 + r * c)
        * 3
        ** sum(
            2 * x - 1 == z for bits, z in zip(tape, (r, c), strict=True) for x in bits
        )
        for r, c in LATENT
    )


@cache
def optimize(w):
    """Search entire contingent answer plans, including the two report branches."""
    best = None
    for action in (0, 1, 2):
        for answers in product(SIGNS, repeat=1 + int(action > 0)):
            hit = 0
            for pair, weight in zip(LATENT, w, strict=True):
                branch = int(action > 0 and pair[action - 1] > 0)
                if answers[branch] == pair[0] * pair[1]:
                    hit += weight
            call = sum(w) if action else 0
            utility = 16 * hit - call
            if best is None or utility > best[0]:
                best = utility, [action, list(answers)], hit, call
    return best[1:]


def walk(tree, tape, depth, initial):
    """Only the next bit of the requested axis may influence traversal."""
    pos = list(depth)
    while tree is not None:
        axis, lo, hi = tree
        if initial and axis == -1:
            return tuple(pos), (lo, hi)
        if axis not in (0, 1) or pos[axis] >= len(tape[axis]):
            raise ValueError("invalid or exhausted axis")
        tree = (lo, hi)[tape[axis][pos[axis]]]
        pos[axis] += 1
    if initial:
        raise ValueError("missing revision branches")
    return tuple(pos), ()


def verifier(grid):
    @cache
    def unanimous(low, high):
        reference = grid[low[0]][low[1]]
        for i in range(low[0], high[0] + 1):
            for j in range(low[1], high[1] + 1):
                if grid[i][j] != reference:
                    raise ArithmeticError("stop permits different full decisions")
        return reference

    def check(tape, depth, revision):
        low, high, full = [], [], []
        for axis, (bits, n) in enumerate(zip(tape, depth, strict=True)):
            shift = (1 - 2 * bits[0]) if revision == axis else 0
            low.append(sum(bits[:n]) + shift)
            high.append(low[-1] + len(bits) - n)
            full.append(sum(bits) + shift)
        decision = unanimous(tuple(low), tuple(high))
        if decision != grid[full[0]][full[1]]:
            raise ArithmeticError("completed and returned decisions differ")
        return decision

    return check


def evaluate(daisy, orchid):
    grid = daisy["grid"]
    if len(grid) != WIDTH + 1 or any(len(row) != WIDTH + 1 for row in grid):
        raise ValueError("wrong count grid")
    (target,) = [
        row["free"]
        for row in orchid["scenarios"]
        if tuple(Q(row[k]) for k in ("h", "beta", "L")) == (Q(1, 2), 4, 8)
    ]
    check = verifier(grid)
    den = 8 * 4 ** (2 * WIDTH)
    tapes = mass = hit = call = before = 0
    extra = [0, 0]
    resumed = [0, 0]
    for a, b in product(product((0, 1), repeat=WIDTH), repeat=2):
        tape = a, b
        w = weights(tape)
        weight = sum(w)
        tapes += 1
        mass += weight
        expected, correct, charged = optimize(w)
        hit += correct
        call += charged
        tree = orchid["trees"][f"{a[0]}{b[0]}"]
        pos, branches = walk(tree, tape, (1, 1), True)
        if check(tape, pos, None) != expected:
            raise ArithmeticError("DAISY disagrees with exhaustive plan search")
        before += weight * (sum(pos) - 2)
        for axis, subtree in enumerate(branches):
            # Edits affect the target, never the law generating unobserved bits.
            end, _ = walk(subtree, tape, pos, False)
            check(tape, end, axis)
            length = sum(end) - sum(pos)
            extra[axis] += weight * length
            resumed[axis] += weight * (length > 0)
    if mass != den:
        raise ArithmeticError("incomplete tape mass")
    policy = {
        "hit": Q(hit, den),
        "call": Q(call, den),
        "net": Q(16 * hit - call, 16 * den),
    }
    # With probability 1/2 no edit is requested. Each edit has probability 1/4.
    cost = {
        "before": Q(before, den),
        "after": Q(sum(extra), 4 * den),
        "resume": Q(sum(resumed), 4 * den),
    }
    cost["cost"] = cost["before"] + 4 * cost["after"] + 8 * cost["resume"]
    for predicted, ref in ((policy, daisy), (cost, target)):
        for field, value in predicted.items():
            if value != Q(ref[field]):
                raise ArithmeticError(f"{field} disagrees with the frozen result")
    return {
        "tapes": tapes,
        "tape_edit_cases": 3 * tapes,
        "policy": policy,
        "free": cost,
        "conditional_on_edit": {
            "axis_order": ["role", "wire"],
            "extra": [Q(v, den) for v in extra],
            "resume": [Q(v, den) for v in resumed],
        },
        "decision_mismatches": 0,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            evaluate(*(json.loads(Path(p).read_text()) for p in sys.argv[1:])),
            sort_keys=True,
            default=str,
            separators=(",", ":"),
        )
    )
