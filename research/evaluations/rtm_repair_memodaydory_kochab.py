"""KOCHAB: exact value of rerecording a fixed event versus a fresh event."""

import json
from fractions import Fraction as Q

WORLDS = ("P", "R")
OBJECTIVES = ("explanation", "now", "next")


def _move(pair, flip):
    u, d = pair
    return ((8 - flip) * u + flip * d, flip * u + (8 - flip) * d)


def _targets(pair, world):
    u, d = pair
    return (3 * u + d, u + 3 * d) if world == "P" else (4 * u, 4 * d)


def _bit(one, bit):
    return one if bit else 50 - one


def _kernel(world, sign, bit, reread, fresh):
    """Event mass by actual T. The second read has denominator 50."""
    result = [0, 0]
    for j, weight in ((1, 3), (-1, 1)):
        actual = sign * j if world == "P" else sign
        one = 43 + 6 * sign * j
        mass = weight * _bit(one, bit)
        if reread is not None:
            # A fresh J has mean 1/2. In P a reread holds the original J.
            again = one if world == "P" and not fresh else 43 + 3 * sign
            mass *= _bit(again, reread)
        result[int(actual < 0)] += mass
    return result


def _law(n, repeat, fresh):
    if n < 1 or (repeat is not None and not 0 <= repeat < n):
        raise ValueError("invalid history length or repeat position")
    reads = (None,) if repeat is None else (0, 1)
    size = (1 << n) * len(reads)
    laws = {}
    for world in WORLDS:
        now = [[0, 0] for _ in range(size)]
        future = [[0, 0] for _ in range(size)]
        for reread in reads:
            for flip in (1, 7):
                # Before each emission we retain only nominal S by observed prefix.
                states = [(1, 1)]
                for i in range(n):
                    extension = [(0, 0)] * (2 * len(states)) if i < n - 1 else []
                    extra = reread if i == repeat else None
                    for bit in (0, 1):
                        a, b = _kernel(world, 1, bit, extra, fresh)
                        c, d = _kernel(world, -1, bit, extra, fresh)
                        for w, (u, v) in enumerate(states):
                            moved = _move((u * (a + b), v * (c + d)), flip)
                            if i < n - 1:
                                extension[2 * w + bit] = moved
                            else:
                                index = (2 * w + bit) * len(reads) + (reread or 0)
                                next_u, next_d = _targets(moved, world)
                                now[index][0] += 32 * (u * a + v * c)
                                now[index][1] += 32 * (u * b + v * d)
                                future[index][0] += next_u
                                future[index][1] += next_d
                    states = extension
        laws[world] = {"now": list(map(tuple, now)), "next": list(map(tuple, future))}
        assert list(map(sum, now)) == list(map(sum, future))
        assert sum(map(sum, now)) == 4 * 8 ** (n - 1) * 200**n * 32 * (
            50 if repeat is not None else 1
        )
    return laws


def distribution(repeat=None, fresh=False):
    """Integer masses in chronological word order. Optional zero-based reread adds a low bit."""
    return _law(8, repeat, fresh)


def _scores(laws, w):
    """Best correct masses for P/R, current T and next T separately."""
    p, r = (laws[k] for k in WORLDS)
    row = [max(sum(p["now"][w]), sum(r["now"][w]))]
    for horizon in ("now", "next"):
        u, d = p[horizon][w]
        a, b = r[horizon][w]
        row.append(max(u + a, d + b))
    return tuple(row)


def _rates(rows, total):
    return {
        k: Q(sum(column), total)
        for k, column in zip(OBJECTIVES, zip(*rows, strict=True), strict=True)
    }


def _adaptive(options, objective, total):
    # Choose before observing the extra bit. Python's max retains the first tie.
    indices = [
        max(range(len(options)), key=lambda i: options[i][w][objective])
        for w in range(len(options[0]))
    ]
    rows = [options[i][w] for w, i in enumerate(indices)]
    return {
        **_rates(rows, total),
        "positions": [indices.count(i) for i in range(len(options))],
    }


def _compare(base, total, fresh):
    options = []
    best = None
    for i in range(8):
        law = distribution(i, fresh)
        rows = []
        for w in range(256):
            even = 2 * w
            probabilities = []
            for k in WORLDS:
                for t in ("now", "next"):
                    pair = law[k][t][even : even + 2]
                    assert tuple(map(sum, zip(*pair, strict=True))) == tuple(
                        50 * x for x in base[k][t][w]
                    )
                probabilities.append(
                    Q(sum(law[k]["now"][even + 1]), 50 * sum(base[k]["now"][w]))
                )
            a, b = probabilities
            gap = abs(a - b)
            if best is None or gap > best["gap"]:
                best = {
                    "position": i + 1,
                    "word": f"{w:08b}",
                    "P": a,
                    "R": b,
                    "gap": gap,
                }
            rows.append(
                tuple(
                    map(
                        sum,
                        zip(_scores(law, even), _scores(law, even + 1), strict=True),
                    )
                )
            )
        options.append(rows)
    if fresh:
        assert best["gap"] == 0
    return {
        "fixed": [_rates(rows, total) for rows in options],
        "adaptive": {k: _adaptive(options, j, total) for j, k in enumerate(OBJECTIVES)},
        "max_gap": best,
    }


def study():
    base = distribution()
    assert list(map(sum, base["P"]["now"])) == list(map(sum, base["R"]["now"]))
    total = 2 * sum(map(sum, base["P"]["now"]))
    return {
        "base": _rates([_scores(base, w) for w in range(256)], total),
        "same": _compare(base, 50 * total, False),
        "fresh": _compare(base, 50 * total, True),
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, default=float, allow_nan=False))
