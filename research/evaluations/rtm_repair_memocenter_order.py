"""R7551. Eight position probes and eight order probes with equal-length calls."""

from itertools import combinations, groupby, pairwise
from math import prod

from rtm_repair_apimemo_text import _pair


def _jump(xs, choose):
    changes = [abs(x - y) for x, y in pairwise(xs)]
    return changes.index(choose(changes))


def _product_span(xs, choose):
    spans = combinations(range(len(xs) + 1), 2)
    return choose(spans, key=lambda ij: prod(xs[ij[0] : ij[1]]))


def _repeat_span(s, choose):
    pairs = ((i, j) for i, j in combinations(range(len(s)), 2) if s[i] == s[j])
    return choose(pairs, key=lambda ij: ij[1] - ij[0])


def _digit(s, direction):
    middle = len(s) // 2
    return next(
        i
        for i in range(middle + direction, len(s) if direction > 0 else -1, direction)
        if s[i].isdigit()
    )


def _level(s, i, threshold):
    start, stop = i, i + 1
    while start and int(s[start - 1]) >= threshold:
        start -= 1
    while stop < len(s) and int(s[stop]) >= threshold:
        stop += 1
    return start, stop


def _read(s, indices):
    return "".join(s[i] for i in indices)


def _points(s, sign):
    return " ".join(sorted(s.split(), key=lambda t: int(t[0]) + sign * int(t[1])))


def _runs(s, descending):
    chunks = ["".join(xs) for _, xs in groupby(s)]
    return "".join(sorted(chunks, key=len, reverse=descending))


def _edge(xs, choose, pos):
    values = xs.copy()
    k = values.index(choose(values))
    values[k], values[pos] = values[pos], values[k]
    return values


def _fields(s, step):
    fields = s.split("|")
    return "|".join(
        x[0] + fields[(i + step) % len(fields)][1] for i, x in enumerate(fields)
    )


def _neighbors(s, step):
    return _read(s, sorted(range(len(s)), key=lambda i: s[(i + step) % len(s)]))


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("smallest absolute jump offset", "largest absolute jump offset"),
            (lambda xs: _jump(xs, min), lambda xs: _jump(xs, max)),
            ([2, 3, 6, 3, 8, 2, 7, 0],),
            ([6, 3, 8, 0, 5, 4, 2, 7],),
            ([4, 7, 3, 6, 5, 1, 9, 2],),
        ),
        _pair(
            ("maximum product interval", "minimum product interval"),
            (lambda xs: _product_span(xs, max), lambda xs: _product_span(xs, min)),
            ([2, -3, 4, 2, 5],),
            ([-4, 2, 3, 0, 2],),
            ([2, -4, 0, 3, 5],),
        ),
        _pair(
            ("closest equal letter endpoints", "most distant equal letter endpoints"),
            (lambda s: _repeat_span(s, min), lambda s: _repeat_span(s, max)),
            ("cabdcbea",),
            ("razzlitr",),
            ("pastelss",),
        ),
        _pair(
            ("nearest digit left of center", "nearest digit right of center"),
            (lambda s: _digit(s, -1), lambda s: _digit(s, 1)),
            ("3abcx7pq9",),
            ("1b8djfe1z",),
            ("4az2xkyg1",),
        ),
        _pair(
            (
                "point quarter turn left around pivot",
                "point quarter turn right around pivot",
            ),
            (
                lambda x, y, u, v: (u - (y - v), v + (x - u)),
                lambda x, y, u, v: (u + (y - v), v - (x - u)),
            ),
            (4, 3, 3, 3),
            (6, 5, 4, 4),
            (3, 7, 4, 5),
        ),
        _pair(
            ("indexed three by three row", "indexed three by three column"),
            (lambda s, k: s[3 * k : 3 * k + 3], lambda s, k: s[k::3]),
            ("blackbird", 1),
            ("something", 0),
            ("footprint", 2),
        ),
        _pair(
            ("keep binary mask positions", "keep complement mask positions"),
            (
                lambda s, mask: "".join(
                    c for c, k in zip(s, mask, strict=True) if k == "1"
                ),
                lambda s, mask: "".join(
                    c for c, k in zip(s, mask, strict=True) if k == "0"
                ),
            ),
            ("castle", "101001"),
            ("pocket", "011100"),
            ("marina", "100110"),
        ),
        _pair(
            ("threshold island start", "threshold island exclusive end"),
            (lambda s, i, t: _level(s, i, t)[0], lambda s, i, t: _level(s, i, t)[1]),
            ("154621388", 2, 4),
            ("912865492", 4, 5),
            ("768951245", 1, 4),
        ),
        _pair(
            (
                "grid reflection across main diagonal",
                "grid reflection across secondary diagonal",
            ),
            (
                lambda s: _read(s, (0, 3, 6, 1, 4, 7, 2, 5, 8)),
                lambda s: _read(s, (8, 5, 2, 7, 4, 1, 6, 3, 0)),
            ),
            ("raspberry",),
            ("hamburger",),
            ("spacetime",),
        ),
        _pair(
            ("rank points by coordinate sum", "rank points by coordinate difference"),
            (lambda s: _points(s, 1), lambda s: _points(s, -1)),
            ("17 63 32",),
            ("28 61 35",),
            ("57 26 83",),
        ),
        _pair(
            ("short runs first", "long runs first"),
            (lambda s: _runs(s, False), lambda s: _runs(s, True)),
            ("aabbbcaa",),
            ("zffzgggg",),
            ("ooopqqop",),
        ),
        _pair(
            ("advance grid perimeter one cell", "retreat grid perimeter one cell"),
            (
                lambda s: _read(s, (3, 0, 1, 6, 4, 2, 7, 8, 5)),
                lambda s: _read(s, (1, 2, 5, 0, 4, 8, 3, 6, 7)),
            ),
            ("limestone",),
            ("newspaper",),
            ("evergreen",),
        ),
        _pair(
            ("exchange minimum with head", "exchange maximum with tail"),
            (lambda xs: _edge(xs, min, 0), lambda xs: _edge(xs, max, -1)),
            ([6, 9, 1, 3],),
            ([5, 3, 8, 2],),
            ([4, 1, 7, 6],),
        ),
        _pair(
            ("borrow next field ending", "borrow preceding field ending"),
            (lambda s: _fields(s, 1), lambda s: _fields(s, -1)),
            ("am|be|do",),
            ("tu|vi|wa",),
            ("mi|po|su",),
        ),
        _pair(
            (
                "stable order by remainder modulo three",
                "stable order by remainder modulo four",
            ),
            (
                lambda xs: sorted(xs, key=lambda x: x % 3),
                lambda xs: sorted(xs, key=lambda x: x % 4),
            ),
            ([5, 8, 1, 6, 3],),
            ([7, 3, 2, 5, 9],),
            ([4, 1, 6, 8, 2],),
        ),
        _pair(
            (
                "order by preceding circular letter",
                "order by following circular letter",
            ),
            (lambda s: _neighbors(s, -1), lambda s: _neighbors(s, 1)),
            ("clamp",),
            ("grape",),
            ("vapor",),
        ),
    )
