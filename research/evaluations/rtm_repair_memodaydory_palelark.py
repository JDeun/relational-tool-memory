"""Observable fault types under reversible diagnostic interventions."""

import json
from collections import defaultdict
from itertools import product

MASKS = (6, 5, 3)
WORLD = tuple(product(range(8), repeat=2))


def read(state, action):
    known, unknown = state
    out = 0 if action & 8 else unknown
    for i, bits in enumerate(MASKS):
        if known & (1 << i) and not action & (1 << i):
            out |= bits
    return out


def signature(s, actions, reference=True):
    y = tuple(read(s, a) for a in actions)
    return y if reference else min(y, tuple(i ^ 7 for i in y))


def partition(actions, reference=True):
    classes = defaultdict(list)
    for s in WORLD:
        classes[signature(s, actions, reference)].append(s)
    return list(classes.values())


def summary(actions, ref):
    groups = partition(actions, ref)
    return {
        "classes": len(groups),
        "largest": max(map(len, groups)),
        "residual_ambiguous": sum(len({h for _, h in g}) > 1 for g in groups),
        "known_ambiguous": sum(len({k for k, _ in g}) > 1 for g in groups),
    }


def study():
    panels = {
        "first": (0,),
        "one": (0, 1, 2, 4),
        "clear": (0, 7),
        "all": range(8),
        "separate": range(16),
    }
    rows = {k: [summary(v, ref) for ref in (False, True)] for k, v in panels.items()}
    pair = ((3, 0), (5, 0))
    assert read(pair[0], 0) == read(pair[1], 0) and read(pair[0], 3) != read(pair[1], 3)
    assert all(read((7, 0), a) == read((0, 7), a) for a in panels["one"])
    assert read((7, 0), 7) != read((0, 7), 7)
    assert all(read((k, h), 7) == h for k, h in WORLD)
    assert all(signature((k, 7), range(8)) == (7,) * 8 for k in range(8))
    # Two inaccessible sources in parallel can implement the same response.
    splits = [(x, y) for x in range(1, 7) for y in range(x + 1, 7) if x | y == 7]
    for x, y in splits:
        assert all(
            (read((k, x), a) | read((k, y), a)) == read((k, 7), a)
            for a in range(8)
            for k in range(8)
        )
    return {"panels": rows, "composite": splits, "repair": [read(s, 3) for s in pair]}


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
