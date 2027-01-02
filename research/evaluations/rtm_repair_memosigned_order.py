"""R7581. Independent position contrasts and equal-content permutations."""

from heapq import heapify
from itertools import accumulate

from rtm_repair_apimemo_text import _pair


def _half(s):
    weights = list(map(int, s))
    total = sum(weights)
    return next(i for i, w in enumerate(accumulate(weights), 1) if 2 * w >= total)


def _window(s, choose):
    i = choose(range(len(s) - 2), key=lambda x: sum(map(int, s[x : x + 3])))
    return i, i + 3


def _earliest(s, pattern):
    i = s.index(pattern[0])
    return i, s.index(pattern[1], i + 1)


def _latest(s, pattern):
    j = s.rindex(pattern[1])
    return s.rindex(pattern[0], 0, j), j


def _grid(s, target, step):
    i, j = divmod(s.index(target), 4)
    start = 8 * (i // 2) + 2 * (j // 2) if step == 1 else 4 * (i % 2) + j % 2
    return "".join(s[start + k * step] for k in (0, 1, 4, 5))


def _bubble(xs, backward):
    out = xs.copy()
    steps = range(len(xs) - 1)
    for i in reversed(steps) if backward else steps:
        if out[i] > out[i + 1]:
            out[i], out[i + 1] = out[i + 1], out[i]
    return out


def _turn(s, n):
    groups = [s[i : i + 3] for i in range(0, len(s), 3)]
    return "".join(g[n:] + g[:n] for g in groups)


def _dial(xs, center):
    def distance(x):
        gap = abs(x - center)
        return min(gap, 10 - gap)

    return sorted(xs, key=distance)


def _cycle(s, indices, k):
    values = list(s)
    ids = list(map(int, indices))
    for i, j in zip(ids, ids[k:] + ids[:k], strict=True):
        values[j] = s[i]
    return "".join(values)


def _heap(xs, sign):
    heap = [sign * x for x in xs]
    heapify(heap)
    return [sign * x for x in heap]


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("offset of preceding digit value", "offset of following digit value"),
            (lambda s, n: s.index(str(n - 1)), lambda s, n: s.index(str(n + 1))),
            ("3580794612", 4),
            ("2631589470", 4),
            ("7846012359", 4),
        ),
        _pair(
            (
                "prefix length reaching half total mass",
                "suffix length reaching half total mass",
            ),
            (_half, lambda s: _half(s[::-1])),
            ("921010101",),
            ("180201102",),
            ("122630210",),
        ),
        _pair(
            ("lightest three-digit interval", "heaviest three-digit interval"),
            (lambda s: _window(s, min), lambda s: _window(s, max)),
            ("123987544",),
            ("821346993",),
            ("349872100",),
        ),
        _pair(
            ("earliest embedded ordered dyad", "latest embedded ordered dyad"),
            (_earliest, _latest),
            ("35325375", "35"),
            ("46794792", "47"),
            ("60396069", "06"),
        ),
        _pair(
            ("main diagonal letters", "secondary diagonal letters"),
            (lambda s: s[::4], lambda s: s[2:7:2]),
            ("riddlebox",),
            ("blueberry",),
            ("dandelion",),
        ),
        _pair(
            ("quadrant containing marker", "same offset in each quadrant"),
            (lambda s, c: _grid(s, c, 1), lambda s, c: _grid(s, c, 2)),
            ("abcdefghijklmnop", "g"),
            ("pythonscriptcode", "i"),
            ("northsoutheastxy", "x"),
        ),
        _pair(
            ("follow two redirects", "trace two redirects upstream"),
            (
                lambda s, i: int(s[int(s[i])]),
                lambda s, i: s.index(str(s.index(str(i)))),
            ),
            ("135702486", 0),
            ("436817052", 1),
            ("875163402", 0),
        ),
        _pair(
            (
                "digit equal to own offset from left",
                "offset of digit equal to distance from right",
            ),
            (
                lambda s: next(i for i, c in enumerate(s) if str(i) == c),
                lambda s: next(i for i, c in enumerate(s) if str(len(s) - 1 - i) == c),
            ),
            ("0abec3fgx",),
            ("p1kmuac1z",),
            ("bq2dmcbq0",),
        ),
        _pair(
            ("single forward bubble pass", "single backward bubble pass"),
            (lambda xs: _bubble(xs, False), lambda xs: _bubble(xs, True)),
            ([4, 3, 5, 1, 2],),
            ([7, 9, 4, 5, 1],),
            ([5, 9, 2, 8, 6],),
        ),
        _pair(
            ("mirror rows across middle row", "mirror columns across middle column"),
            (
                lambda s: s[6:] + s[3:6] + s[:3],
                lambda s: s[:3][::-1] + s[3:6][::-1] + s[6:][::-1],
            ),
            ("starlight",),
            ("barracuda",),
            ("pistachio",),
        ),
        _pair(
            ("rotate each triple one place", "rotate each triple two places"),
            (lambda s: _turn(s, 1), lambda s: _turn(s, 2)),
            ("magnet",),
            ("pickle",),
            ("badger",),
        ),
        _pair(
            ("sort words by second letter", "sort words by penultimate letter"),
            (
                lambda s: " ".join(sorted(s.split(), key=lambda w: w[1])),
                lambda s: " ".join(sorted(s.split(), key=lambda w: w[-2])),
            ),
            ("door boat shoe",),
            ("dune star hill",),
            ("frog pine gold",),
        ),
        _pair(
            ("rank digits by linear distance", "rank digits by dial distance"),
            (lambda xs, c: sorted(xs, key=lambda x: abs(x - c)), _dial),
            ([9, 3, 7, 2], 1),
            ([1, 8, 5, 3], 9),
            ([7, 2, 9, 5], 0),
        ),
        _pair(
            ("order letters by character code", "order letters ignoring case"),
            (
                lambda s: "".join(sorted(s)),
                lambda s: "".join(sorted(s, key=str.casefold)),
            ),
            ("AbBeDr",),
            ("LuCkyZ",),
            ("pOlKaS",),
        ),
        _pair(
            (
                "send letter to next marked index",
                "send letter to preceding marked index",
            ),
            (lambda s, ix: _cycle(s, ix, 1), lambda s, ix: _cycle(s, ix, 2)),
            ("pencil", "024"),
            ("planet", "135"),
            ("drawer", "014"),
        ),
        _pair(
            ("min heap layout", "max heap layout"),
            (lambda xs: _heap(xs, 1), lambda xs: _heap(xs, -1)),
            ([3, 8, 4, 1, 5],),
            ([6, 9, 2, 3, 4],),
            ([7, 6, 1, 2, 8],),
        ),
    )
