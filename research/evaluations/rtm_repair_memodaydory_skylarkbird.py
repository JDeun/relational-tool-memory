"""Count a possible future rotation without reading after the first decision."""

import json
from fractions import Fraction as Q
from functools import cache

import rtm_repair_memodaydory_ospreyhawk as o


def children(x, i):
    return [x[:i] + (b,) + x[i + 1 :] for b in (0, 1)]


def costs(w):
    after = w[-1:] + w[:-1]

    @cache
    def second(x):
        if o.done(after, x):
            return Q(0)
        return 1 + min(
            sum(second(v) for v in children(x, i)) / 2 for i, a in enumerate(x) if a < 0
        )

    @cache
    def visit(x, mode):
        if o.done(w, x):
            return Q(0), Q(3, 4) * second(x)
        options = []
        for i, a in enumerate(x):
            if a >= 0:
                continue
            A, B = (visit(v, mode) for v in children(x, i))
            options.append((1 + (A[0] + B[0]) / 2, 1 + (A[1] + B[1]) / 2))
        if mode == "greedy":
            return options[0]
        if mode == "first":
            return min(options)
        return min(options, key=lambda p: p[::-1])

    out = {
        key: list(map(str, visit(o.EMPTY, key))) for key in ("greedy", "first", "both")
    }
    return dict(w=w, **out)


if __name__ == "__main__":
    print(json.dumps([costs(w) for w in o.GRID], sort_keys=True))
