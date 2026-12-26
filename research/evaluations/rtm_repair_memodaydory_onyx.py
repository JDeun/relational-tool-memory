"""ONYX. Exact probe regions as a function of event-link probability."""

import json
from fractions import Fraction as Q
from itertools import combinations, pairwise

import rtm_repair_memodaydory_alhena as a
import rtm_repair_memodaydory_zenith as z

USES = {"now": 256, "next": 1024}
GRID = (Q(0), Q(1, 2), Q(1))
SLOTS = {7: (1, 2), 8: (3, 4)}


def _breaks(points, fresh, linked):
    """Pull each ZENITH belief boundary back through the two device masses."""
    u, d = fresh
    v, e = linked
    if min(u + d, v + e) <= 0:
        raise ValueError("empty result branch")
    for p in points:
        # At belief p, the affine mass U - p*(U+D) vanishes.
        x = u * p.denominator - (u + d) * p.numerator
        y = v * p.denominator - (v + e) * p.numerator
        if x * y < 0:
            yield Q(x, x - y)


def _reward(book, fresh, linked, q):
    left = q.denominator - q.numerator
    u = fresh[0] * left + linked[0] * q.numerator
    d = fresh[1] * left + linked[1] * q.numerator
    row = book.raw(Q(u, u + d))
    return u * row[3] + d * row[7]


def _gains(book, fresh, linked, n, q):
    base = _reward(book, fresh[0], linked[0], q)
    cost = sum(fresh[0]) * book.mass * q.denominator
    out = {0: Q(0)}
    for action, slots in SLOTS.items():
        value = sum(_reward(book, fresh[j], linked[j], q) for j in slots)
        out[action] = Q((value - base) * n - cost, 128 * n * cost)
    return out


def _intercept(x, y, u, v):
    return x + (y - x) * u / (u - v)


def _interval(lo, hi, left, right):
    return {"lo": str(lo), "hi": str(hi), "left_closed": left, "right_closed": right}


def _positive(nodes):
    """A fixed probe optimizes over a family of affine policies.

    Its value is convex, since the maximum of affine values is convex.
    The no-probe payoff and fee are constant. The nonpositive sublevel is
    therefore a closed interval, possibly a singleton or empty.
    """
    slopes = [(v - u) / (y - x) for (x, u), (y, v) in pairwise(nodes)]
    if any(a > b for a, b in pairwise(slopes)):
        raise ArithmeticError("nonconvex probe")
    below = [i for i, (_, val) in enumerate(nodes) if val <= 0]
    if not below:
        return [_interval(0, 1, True, True)]
    out = []
    for i, j in ((below[0], below[0] - 1), (below[-1], below[-1] + 1)):
        if not 0 <= j < len(nodes):
            continue
        x, u = nodes[i]
        y, v = nodes[j]
        cut = _intercept(x, y, u, v)
        out.append(
            _interval(0, cut, True, False) if j < i else _interval(cut, 1, False, True)
        )
    return out


def _best(row):
    return max((0, 7, 8), key=row.__getitem__)


def _envelope(grid, scores):
    # Between adjacent knots all three actions are affine. Split each
    # interval at pairwise crossings and evaluate the isolated ties too.
    parts = []

    def add(lo, hi, closed, action):
        if parts and parts[-1]["action"] == action:
            parts[-1].update(hi=str(hi), right_closed=closed)
        else:
            parts.append({"action": action, **_interval(lo, hi, closed, closed)})

    for x, y in pairwise(grid):
        left, right = scores[x], scores[y]
        cuts = {x, y}
        for i, j in combinations((0, 7, 8), 2):
            u, v = left[i] - left[j], right[i] - right[j]
            if u * v < 0:
                cuts.add(_intercept(x, y, u, v))

        def choose(p, x=x, y=y, left=left, right=right):
            return _best({i: (y - p) * left[i] + (p - x) * right[i] for i in left})

        for lo, hi in pairwise(sorted(cuts)):
            add(lo, lo, True, choose(lo))
            add(lo, hi, False, choose((lo + hi) / 2))
    add(grid[-1], grid[-1], True, _best(scores[grid[-1]]))
    return parts


def profile(book, fresh, linked, n):
    if fresh[0] != linked[0]:
        raise ValueError("device changes the baseline")
    cuts = set(GRID)
    for j in range(1, 5):
        cuts.update(_breaks(book.points, fresh[j], linked[j]))
    grid = sorted(cuts)
    scores = {q: _gains(book, fresh, linked, n, q) for q in grid}
    out = {
        "knots": len(grid),
        "actions": {str(q): _best(scores[q]) for q in GRID},
        "policy": _envelope(grid, scores),
    }
    for action in SLOTS:
        out[str(action)] = {
            "gain_mu": {str(q): float(scores[q][action] * 10**6) for q in GRID},
            "strict": _positive([(q, scores[q][action]) for q in grid]),
        }
    return out


def study():
    book = z.compile_book()
    laws = a.laws()
    return {
        h: {
            f"{i // 5:03b}": profile(
                book, laws["fresh"][h][i : i + 5], laws["original"][h][i : i + 5], n
            )
            for i in range(0, 40, 5)
        }
        for h, n in USES.items()
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
