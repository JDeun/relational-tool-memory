"""WEIR: exact counterfactual read differences when key, value and gates change.

No tensors, fits, labels, or FERRY artifacts. Ignore the same constant readout
scaling on both sides, as in EDDY's two-channel rational reference.
"""

import json
from dataclasses import replace
from fractions import Fraction as F
from itertools import product

import rtm_repair_memodaydory_eddy_law as e


def add(x, y):
    return tuple(a + b for a, b in zip(x, y, strict=True))


def mul(s, x):
    return tuple(s * a for a in x)


def dot(x, y):
    return sum(a * b for a, b in zip(x, y, strict=True))


def project(direction, updates):
    """Return the pullback and additive response before the shared updates."""
    q = direction
    bias = (F(0),) * len(updates[0][2])
    for k, b, v in reversed(updates):
        alpha = b * dot(q, k)
        bias = add(bias, mul(alpha, v))
        q = add(q, mul(-alpha, k))
    return q, bias


def factors(case):
    r = mul(case.tail_decay, project(case.query, case.tail)[0])

    def pair(direction):
        q, c = project(direction, case.early)
        return tuple(dot(q, col) for col in zip(*case.state, strict=True)), c

    return r, pair


def correction(case, updated):
    for name in ("query", "early", "tail", "state", "tail_decay"):
        if getattr(case, name) != getattr(updated, name):
            raise ValueError(
                "The common operators, query and initial state must stay fixed"
            )
    r, pair = factors(case)

    def innovation(x, omit=False):
        bk, ck = pair(x.key)
        residual = add(x.value, mul(-1, ck))
        if not omit:
            residual = add(residual, mul(-x.stop_decay, bk))
        return mul(x.beta * dot(r, x.key), residual)

    total = add(
        mul(updated.stop_decay - case.stop_decay, pair(r)[0]), mul(-1, innovation(case))
    )
    return add(total, innovation(updated)), add(total, innovation(updated, True))


def edit(case, turn, halve, switch):
    x, y = case.key
    return replace(
        case,
        key=(-y, x) if turn else (x, y),
        beta=1 - case.beta if switch else case.beta,
        stop_decay=case.stop_decay * (F(1, 2) if halve else 1),
        value=add(case.value, case.correction),
    )


def full_check():
    groups = {}
    for case in e._grid():
        _, base = e.replay(case)
        for flags in product((False, True), repeat=3):
            name = "".join(str(int(b)) for b in flags)
            group = groups.setdefault(
                name, {"cases": 0, "mismatch": 0, "omitErrors": 0}
            )
            updated = edit(case, *flags)
            _, new = e.replay(updated)
            ref = tuple(y - x for x, y in zip(base, new, strict=True))
            prediction, omit = correction(case, updated)
            group["cases"] += 1
            group["mismatch"] += prediction != ref
            group["omitErrors"] += omit != ref
    return groups


def responses(bits, m):
    """Closed finite family with two columns, r_i=1/2, C=0 and v=0."""
    if (
        m not in (1, 2, 3, 4)
        or len(bits) != 2 * min(m + 1, 4)
        or any(x not in (0, 1) for x in bits)
    ):
        raise ValueError("Invalid state")
    entries = tuple(bits) + (0,) * (8 - len(bits))
    codes = []
    for i, g, b in product(range(m), (F(1), F(1, 2)), (F(1, 3), F(2, 3))):
        # Evaluate the four rows of the last state, then read with r.
        y = []
        for j in range(2):
            rows = [g * u for u in entries[j::2]]
            rows[i] -= b * rows[i]
            y.append(sum(rows) / 2)
        codes.append(tuple(y))
    old = codes[0]
    return old, tuple(add(y, mul(-1, old)) for y in codes)


def distinguish(m):
    n = 2 * min(m + 1, 4)
    initial = {}
    table = set()
    example = None
    for bits in product((0, 1), repeat=n):
        read, edits = responses(bits, m)
        table.add(edits)
        if read not in initial:
            initial[read] = (bits, edits)
        elif example is None:
            left, other = initial[read]
            for i, (x, y) in enumerate(zip(other, edits, strict=True)):
                if x != y:
                    example = {
                        "left": list(left),
                        "right": list(bits),
                        "old": list(map(str, read)),
                        "editIndex": i,
                        "deltaLeft": list(map(str, x)),
                        "deltaRight": list(map(str, y)),
                    }
                    break
    return {
        "keys": m,
        "states": 2**n,
        "distinctDeltaTables": len(table),
        "distinctOldReads": len(initial),
        "oldReadCollision": example,
    }


def verify():
    groups = full_check()
    families = [distinguish(m) for m in range(1, 5)]
    return {
        "bitOrder": ["rotateKey", "halveDecay", "flipGate"],
        "groups": groups,
        "families": families,
        "passed": len(groups) == 8
        and all(g["cases"] == 1024 and not g["mismatch"] for g in groups.values())
        and all(d["states"] == d["distinctDeltaTables"] for d in families),
    }


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2, sort_keys=True, allow_nan=False))
