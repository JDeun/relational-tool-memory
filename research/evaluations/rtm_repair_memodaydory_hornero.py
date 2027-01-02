"""HORNERO. Infinite-observation limits with persistent intervention faults."""

import json
from collections import defaultdict
from fractions import Fraction as Q
from itertools import combinations, product
from math import prod

ACTIONS = "NEGLV"
VARIABLES = "CKGL"
PRIOR = ({1: 2, -1: 1, 0: 1}, {1: 3, -1: 1}, {1: 3, -1: 1}, {1: 3, 0: 1})
STATES = tuple(product(*PRIOR))
DENOM = 4 ** len(VARIABLES)


def weight(state):
    return prod(table[v] for table, v in zip(PRIOR, state, strict=True))


def positive(state, actions):
    """Exact response laws in the supplied action order."""
    c, k, g, l = state
    means = {"N": c * k * g * l, "E": k, "G": g, "L": 2 * l - 1, "V": c}
    return tuple(Q(16 + 9 * means[a], 32) for a in actions)


def partition(actions):
    cells = defaultdict(list)
    for state in STATES:
        cells[positive(state, actions)].append(state)
    return dict(cells)


def best_mass(cell, index):
    # index=None asks for the entire state, not its separately guessed marginals.
    totals = defaultdict(int)
    for state in cell:
        key = state if index is None else state[index]
        totals[key] += weight(state)
    return max(totals.values())


def limits(actions):
    cells = partition(actions)
    mass = sum(weight(s) for cell in cells.values() for s in cell)
    assert mass == DENOM
    out = {"classes": len(cells)}
    for name, index in [*zip(VARIABLES, range(4), strict=True), ("joint", None)]:
        hits = sum(best_mass(cell, index) for cell in cells.values())
        out[name] = Q(hits, mass)
    out["unresolved_C"] = Q(
        sum(
            weight(s)
            for cell in cells.values()
            if len({s[0] for s in cell}) > 1
            for s in cell
        ),
        mass,
    )
    out["unresolved_joint"] = Q(
        sum(weight(s) for cell in cells.values() if len(cell) > 1 for s in cell), mass
    )
    assert (out["joint"] == 1) == (len(cells) == len(STATES))
    assert (out["C"] == 1) == (out["unresolved_C"] == 0)
    return out


def witness(actions, left, right):
    assert left in STATES and right in STATES and left[0] != right[0]
    p = positive(left, actions)
    assert p == positive(right, actions)
    return {
        "left": left,
        "right": right,
        "positive": p,
        "prior": [Q(weight(s), DENOM) for s in (left, right)],
    }


def minimal(rows, target):
    perfect = [a for a, v in rows.items() if v[target] == 1]
    return [a for a in perfect if not any(set(b) < set(a) for b in perfect)]


def study():
    names = [
        "".join(t) for n in range(len(ACTIONS) + 1) for t in combinations(ACTIONS, n)
    ]
    assert len(names) == 2 ** len(ACTIONS)
    rows = {a: limits(a) for a in names}
    for a in names:
        for b in names:
            if set(a) < set(b):
                assert all(rows[a][k] <= rows[b][k] for k in (*VARIABLES, "joint"))
    smallest = {k: minimal(rows, k) for k in (*VARIABLES, "joint")}
    examples = {
        "N": witness("N", (1, 1, 1, 1), (-1, -1, 1, 1)),
        "NEGL": witness("NEGL", (1, 1, 1, 0), (-1, 1, 1, 0)),
    }
    return {
        "order": VARIABLES,
        "rows": rows,
        "minimal": smallest,
        "shortest": {
            k: [a for a in v if len(a) == min(map(len, v))] for k, v in smallest.items()
        },
        "examples": examples,
        "classes": {
            a: [
                {
                    "positive": p,
                    "states": cell,
                    "mass": Q(sum(map(weight, cell)), DENOM),
                }
                for p, cell in sorted(partition(a).items())
            ]
            for a in names
        },
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=str, separators=(",", ":")))
