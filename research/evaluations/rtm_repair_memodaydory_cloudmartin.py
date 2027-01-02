"""Replay revisions through the actual action log. Never mutate spoken predictions."""

import json
from collections import Counter
from fractions import Fraction as Q
from itertools import product

from rtm_repair_memodaydory_cedartern import PANEL, U, signal


def observe(p, i, y):
    a = [v * (7 if signal(k, i) == y else 1) for k, v in enumerate(p)]
    return tuple(v / sum(a) for v in a)


def state(p):
    prob = {i: sum(v * signal(k, i) for k, v in enumerate(p)) for i in U}
    # Equal independent bit errors make entropy gain monotonic in balance.
    q = min(PANEL, key=lambda i: abs(prob[i] - Q(1, 2)))
    return p, q, tuple(int(prob[i] > Q(1, 2)) for i in U)


def history(y, auto):
    p = (Q(1, 4),) * 4
    rows = []
    for rid, b in enumerate(y):
        _, q, ans = state(p)
        i = q if auto else PANEL[rid]
        rows.append((rid, i, ans[i], b))
        p = observe(p, i, b)
    return tuple(rows)


def replay(rows, changes, unique=True):
    p = (Q(1, 4),) * 4
    seen = {}
    for r, i, a, b in rows:
        if unique and r in seen:
            if seen[r] != (i, a, b):
                raise ValueError("inconsistent duplicate")
            continue
        seen[r] = (i, a, b)
        p = observe(p, i, changes.get(r, b))
    return state(p)


def measure(auto):
    c = Counter()
    for y in product(range(2), repeat=3):
        rows = history(y, auto)
        dup = rows + rows[1:2] * 3
        before = replay(rows, {})
        assert replay(dup, {}) == before
        c["copied"] += int(replay(dup, {}, False) != before)
        for i in range(3):
            v = {i: 1 - y[i]}
            new = replay(dup, v)
            assert replay(rows, v) == new
            assert replay(dup, {}) == before and replay(dup, v) == new
            alt = history([v.get(j, t) for j, t in enumerate(y)], auto)
            c["edits"] += 1
            c["different_actions"] += int([t[1] for t in alt] != [t[1] for t in rows])
            c["wrong_posterior"] += int(replay(alt, {})[0] != new[0])
            for key, a, b in zip(
                ("belief", "next", "predictions"), before, new, strict=True
            ):
                c[key] += int(a != b)
    return dict(c)


def study():
    rows = history([0, 0, 0], False)
    return {
        "fixed": measure(False),
        "adaptive": measure(True),
        "example": [
            (list(map(str, p)), i, ans)
            for p, i, ans in [replay(rows, {}), replay(rows, {0: 1})]
        ],
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True))
