"""BAROMETER. Exact observation laws for a single reference tool."""

import json
from collections import defaultdict
from fractions import Fraction
from itertools import combinations, product
from typing import NamedTuple


class World(NamedTuple):
    a: Fraction
    h: Fraction
    r: Fraction
    c: Fraction


ERRORS = (Fraction(1, 8), Fraction(1, 4), Fraction(3, 8))
RATES = tuple(Fraction(i, 4) for i in range(5))
NUISANCE = (Fraction(0), Fraction(1, 2), Fraction(1))
STATES = tuple(product((0, 1), repeat=2))  # (polarity, error)
DEPTHS = (1, 2, 3)


def state_law(world, previous=None):
    """Independent polarity and sensor transitions, conditional on the last state."""
    a, h, r, c = world
    if previous is not None:
        polarity, error = previous
        h = (1 - r) * polarity + r * h
        a = c * error + (1 - c) * a
    return {(p, e): (h if p else 1 - h) * (a if e else 1 - a) for p, e in STATES}


def joint_law(world, depth):
    """Probabilities of binary strings in lexicographic order, leading zeros included."""
    if depth < 1:
        raise ValueError("depth must be positive")
    initial = state_law(world)
    transition = {state: state_law(world, state) for state in STATES}
    probabilities = [Fraction(0)] * (2**depth)
    for path in product(STATES, repeat=depth):
        mass = initial[path[0]]
        index = 0
        for i, (polarity, error) in enumerate(path):
            if i:
                mass *= transition[path[i - 1]][path[i]]
            index = 2 * index + (polarity ^ error)
        probabilities[index] += mass
    if sum(probabilities) != 1 or min(probabilities) < 0:
        raise ArithmeticError("invalid path probabilities")
    return tuple(probabilities)


def classes(laws):
    """Group worlds by their full observable law, ignoring nuisance labels."""
    groups = defaultdict(list)
    for world, law in laws.items():
        groups[law].append(world)
    return groups


def summarize(groups):
    ambiguous = []
    h_conflicts = 0
    conflicting_world_pairs = 0
    for law, worlds in groups.items():
        targets = sorted({(w.a, w.h) for w in worlds})
        if len(targets) == 1:
            continue
        distinct_h = len({w.h for w in worlds})
        h_conflicts += distinct_h > 1
        conflicting_world_pairs += sum(x.h != y.h for x, y in combinations(worlds, 2))
        ambiguous.append(
            {
                "law": law,
                "ah": targets,
                "distinct_h": distinct_h,
                "worlds": len(worlds),
            }
        )
    return {
        "worlds": sum(map(len, groups.values())),
        "law_classes": len(groups),
        "ah_conflict_classes": len(ambiguous),
        "h_conflict_classes": h_conflicts,
        "h_conflict_world_pairs": conflicting_world_pairs,
        "conflicts": ambiguous,
    }


def iid_witness(groups):
    """Find a shared law that persists at arbitrary depth under full refresh."""
    for law, worlds in groups.items():
        for x, y in combinations(worlds, 2):
            if x.h == y.h:
                continue
            # For every previous hidden state, the new joint state has its
            # initial law. Thus observations are iid even given the whole past.
            if not all(
                state_law(w, state) == state_law(w) for w in (x, y) for state in STATES
            ):
                continue
            q = joint_law(x, 1)[1]
            if joint_law(y, 1)[1] != q:
                continue
            return {
                "worlds": [x._asdict(), y._asdict()],
                "joint_law_depth_2": law,
                "transition_rows_equal_initial": True,
                "iid_p_one": q,
                "any_string_probability": "q**ones * (1-q)**zeros",
            }
    raise ValueError("no different-h iid witness")


def study():
    rows = []
    for depth in DEPTHS:
        laws = {}
        fixed = []
        for r, c in product(NUISANCE, repeat=2):
            worlds = (World(a, h, r, c) for a, h in product(ERRORS, RATES))
            subset = {w: joint_law(w, depth) for w in worlds}
            laws.update(subset)
            groups = classes(subset)
            fixed.append({"r": r, "c": c, **summarize(groups)})
            if depth == 2 and r == 1 and c == 0:
                witness = iid_witness(groups)
        rows.append(
            {
                "depth": depth,
                "varying": summarize(classes(laws)),
                "fixed": fixed,
            }
        )
    return {
        "study": "BAROMETER",
        "grid": {"a": ERRORS, "h": RATES, "r": NUISANCE, "c": NUISANCE},
        "law_order": "lexicographic binary strings of the given depth",
        "rows": rows,
        "all_depths_witness": witness,
    }


if __name__ == "__main__":
    print(json.dumps(study(), default=str, sort_keys=True, indent=2))
