"""R7536. New position, interval, and reordering tasks for two-record memory."""

import heapq
import re
from itertools import combinations, permutations

from rtm_repair_apimemo_text import _pair


def _palindrome(s, width):
    for start in range(len(s) - width + 1):
        part = s[start : start + width]
        if part == part[::-1]:
            return start
    raise ValueError("No matching palindrome")


def _target_range(xs, target, select):
    spans = (
        (i, j) for i, j in combinations(range(len(xs) + 1), 2) if sum(xs[i:j]) == target
    )
    return select(spans, key=lambda ij: ij[1] - ij[0])


def _rotation_index(s, select):
    return select(range(len(s)), key=lambda i: s[i:] + s[:i])


def _stride(s, start, step):
    return "".join(s[(start + i * step) % len(s)] for i in range(3))


def _squares(s, parity):
    return "".join(c for i, c in enumerate(s) if (i // 4 + i % 4) % 2 == parity)


def _records(xs, select):
    return [
        i
        for i in range(1, len(xs))
        if select(xs[: i + 1]) == xs[i] and xs[i] not in xs[:i]
    ]


def _neighbor(s, step):
    orders = sorted({"".join(chars) for chars in permutations(s)})
    return orders[orders.index(s) + step]


def _bubble(xs, backward):
    out = xs.copy()
    offsets = range(len(out) - 1)
    for i in reversed(offsets) if backward else offsets:
        if out[i] > out[i + 1]:
            out[i], out[i + 1] = out[i + 1], out[i]
    return out


def _diagonals(s, direction):
    indices = sorted(range(9), key=lambda i: (i // 3 + i % 3, direction * (i // 3)))
    return "".join(s[i] for i in indices)


def _eliminate(s, direction):
    remaining = list(s)
    out = []
    i = 0
    while remaining:
        i = (i + direction) % len(remaining)
        out.append(remaining.pop(i))
        if direction < 0:
            i -= 1
    return "".join(out)


def _heap(xs, sign):
    heap = []
    for x in xs:
        heapq.heappush(heap, sign * x)
    return [sign * x for x in heap]


def _reverse_region(s, start, end, inside):
    positions = [i for i in range(len(s)) if (start <= i < end) == inside]
    out = list(s)
    for dst, src in zip(positions, reversed(positions), strict=True):
        out[dst] = s[src]
    return "".join(out)


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            (
                "first three-letter palindrome offset",
                "first four-letter palindrome offset",
            ),
            (lambda s: _palindrome(s, 3), lambda s: _palindrome(s, 4)),
            ("abacdeed",),
            ("fghhgjkj",),
            ("lypappa",),
        ),
        _pair(
            ("shortest target sum interval", "longest target sum interval"),
            (
                lambda xs, t: _target_range(xs, t, min),
                lambda xs, t: _target_range(xs, t, max),
            ),
            ([1, 1, 2, 6, 4], 4),
            ([3, 6, 1, 2, 3], 6),
            ([5, 2, 1, 2, 4, 1], 5),
        ),
        _pair(
            ("chess square file reflection", "chess square rank reflection"),
            (
                lambda s: "hgfedcba"["abcdefgh".index(s[0])] + s[1],
                lambda s: s[0] + str(9 - int(s[1])),
            ),
            ("b3",),
            ("f7",),
            ("d1",),
        ),
        _pair(
            ("forward ring displacement", "backward ring displacement"),
            (lambda n, x, y: (y - x) % n, lambda n, x, y: (x - y) % n),
            (9, 7, 1),
            (11, 4, 2),
            (12, 5, 10),
        ),
        _pair(
            (
                "lexicographically least rotation offset",
                "lexicographically greatest rotation offset",
            ),
            (lambda s: _rotation_index(s, min), lambda s: _rotation_index(s, max)),
            ("aabbab",),
            ("abbaca",),
            ("babccb",),
        ),
        _pair(
            (
                "forward circular stride two sample",
                "backward circular stride two sample",
            ),
            (lambda s, i: _stride(s, i, 2), lambda s, i: _stride(s, i, -2)),
            ("apricot", 1),
            ("orchard", 5),
            ("journey", 0),
        ),
        _pair(
            (
                "even color squares of two by four board",
                "odd color squares of two by four board",
            ),
            (lambda s: _squares(s, 0), lambda s: _squares(s, 1)),
            ("sunlight",),
            ("elephant",),
            ("mountain",),
        ),
        _pair(
            ("strict new high positions", "strict new low positions"),
            (lambda xs: _records(xs, max), lambda xs: _records(xs, min)),
            ([5, 6, 4, 3, 7],),
            ([4, 6, 8, 3, 1],),
            ([5, 2, 7, 1, 9],),
        ),
        _pair(
            ("next lexical permutation", "previous lexical permutation"),
            (lambda s: _neighbor(s, 1), lambda s: _neighbor(s, -1)),
            ("bare",),
            ("tune",),
            ("echo",),
        ),
        _pair(
            ("one forward bubble pass", "one backward bubble pass"),
            (lambda xs: _bubble(xs, False), lambda xs: _bubble(xs, True)),
            ([8, 2, 5, 1],),
            ([4, 9, 6, 2],),
            ([7, 1, 3, 5],),
        ),
        _pair(
            ("move hyphens one position earlier", "move hyphens one position later"),
            (
                lambda s: re.sub(r"([a-z])-", r"-\1", s),
                lambda s: re.sub(r"-([a-z])", r"\1-", s),
            ),
            ("ab-cde-fg",),
            ("fi-res-to-ne",),
            ("cus-tom-ize",),
        ),
        _pair(
            ("ascending rows per antidiagonal", "descending rows per antidiagonal"),
            (lambda s: _diagonals(s, 1), lambda s: _diagonals(s, -1)),
            ("bookshelf",),
            ("adventure",),
            ("snowflake",),
        ),
        _pair(
            (
                "clockwise alternate elimination order",
                "counterclockwise alternate elimination order",
            ),
            (lambda s: _eliminate(s, 1), lambda s: _eliminate(s, -1)),
            ("tiger",),
            ("lilacs",),
            ("pixel",),
        ),
        _pair(
            ("incremental minimum heap layout", "incremental maximum heap layout"),
            (lambda xs: _heap(xs, 1), lambda xs: _heap(xs, -1)),
            ([7, 5, 1, 8],),
            ([2, 9, 3, 4],),
            ([6, 1, 5, 7, 2],),
        ),
        _pair(
            (
                "cluster letters by first appearance",
                "cluster letters by last appearance",
            ),
            (
                lambda s: "".join(sorted(s, key=s.index)),
                lambda s: "".join(sorted(s, key=s.rindex)),
            ),
            ("abcbac",),
            ("reddere",),
            ("tartan",),
        ),
        _pair(
            ("reverse enclosed letters", "reverse exterior letters"),
            (
                lambda s, i, j: _reverse_region(s, i, j, True),
                lambda s, i, j: _reverse_region(s, i, j, False),
            ),
            ("bishop", 1, 4),
            ("breeze", 2, 5),
            ("marigold", 2, 6),
        ),
    )
