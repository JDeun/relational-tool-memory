"""R7503. New boundary and ordering tasks on short Python literals."""

import re
from collections import Counter
from itertools import pairwise

from rtm_repair_apimemo_text import _pair


def _unique(s):
    counts = Counter(s)
    return next(i for i, c in enumerate(s) if counts[c] == 1)


def _duplicate(s):
    return next(i for i, c in enumerate(s) if c in s[:i])


def _crossing(xs, sign):
    return next(
        i for i, (a, b) in enumerate(pairwise(xs), 1) if sign * a < 0 < sign * b
    )


def _window(xs, select):
    return select(range(len(xs) - 1), key=lambda i: xs[i] + xs[i + 1])


def _boundaries(s, digit):
    return tuple(
        i
        for i, (a, b) in enumerate(pairwise(s), 1)
        if a.isdigit() != b.isdigit() and b.isdigit() == digit
    )


def _occurrence(s, symbol, n):
    return [i for i, c in enumerate(s) if c == symbol][n - 1]


def _permute(s, order):
    return "".join(s[i] for i in order)


def _exchange(xs, i, step):
    out = xs.copy()
    j = (i + step) % len(xs)
    out[i], out[j] = out[j], out[i]
    return out


def _triples(s, order):
    return "".join(_permute(s[i : i + 3], order) for i in range(0, len(s), 3))


def _swap_letters(s, i):
    a, b = map(list, s.split())
    a[i], b[i] = b[i], a[i]
    return "".join(a) + " " + "".join(b)


def entries() -> tuple:
    return (
        _pair(
            ("first singleton index", "first previously seen character index"),
            (_unique, _duplicate),
            ("abcdea",),
            ("abcb",),
            ("ababc",),
        ),
        _pair(
            (
                "first strict upward zero crossing",
                "first strict downward zero crossing",
            ),
            (lambda xs: _crossing(xs, 1), lambda xs: _crossing(xs, -1)),
            ([-2, 3, 2, 1, 4, 2, -4],),
            ([4, 7, -1, -2, -5, 9],),
            ([-3, -4, -7, 2, -6],),
        ),
        _pair(
            ("largest adjacent sum offset", "smallest adjacent sum offset"),
            (lambda xs: _window(xs, max), lambda xs: _window(xs, min)),
            ([2, 1, 3, 2, 4, 6, 9],),
            ([6, 8, 9, 3, 1, 2, 4],),
            ([7, 4, 6, 8, 1, 9, 3],),
        ),
        _pair(
            ("digit to letter transitions", "letter to digit transitions"),
            (lambda s: _boundaries(s, False), lambda s: _boundaries(s, True)),
            ("a12b3c",),
            ("12ab4c2",),
            ("a2b345ca",),
        ),
        _pair(
            ("retain marked interval", "omit marked interval"),
            (lambda s, i, j: s[i:j], lambda s, i, j: s[:i] + s[j:]),
            ("marble", 1, 4),
            ("garnet", 2, 5),
            ("painting", 2, 6),
        ),
        _pair(
            ("second marker offset", "third marker offset"),
            (
                lambda s, mark: _occurrence(s, mark, 2),
                lambda s, mark: _occurrence(s, mark, 3),
            ),
            ("aaexaay", "a"),
            ("-x-ab-g-", "-"),
            ("oakoakloo", "o"),
        ),
        _pair(
            ("intersection interval endpoints", "covering interval endpoints"),
            (
                lambda a, b, c, d: (max(a, c), min(b, d)),
                lambda a, b, c, d: (min(a, c), max(b, d)),
            ),
            (2, 8, 5, 10),
            (4, 12, 1, 7),
            (3, 9, 6, 8),
        ),
        _pair(
            ("capitalized token bounds", "integer token bounds"),
            (
                lambda s: re.search("[A-Z]+", s).span(),
                lambda s: re.search("[0-9]+", s).span(),
            ),
            ("CO a 42",),
            ("314 GB",),
            ("n 5 RED",),
        ),
        _pair(
            ("serpentine rows of two by three", "serpentine columns of two by three"),
            (
                lambda s: _permute(s, (0, 1, 2, 5, 4, 3)),
                lambda s: _permute(s, (0, 3, 4, 1, 2, 5)),
            ),
            ("cobalt",),
            ("brandy",),
            ("meadow",),
        ),
        _pair(
            ("exchange with circular predecessor", "exchange with circular successor"),
            (lambda xs, i: _exchange(xs, i, -1), lambda xs, i: _exchange(xs, i, 1)),
            ([2, 7, 5, 9], 1),
            ([1, 3, 6, 4], 2),
            ([5, 8, 4, 2], 0),
        ),
        _pair(
            ("reverse prefix only", "reverse suffix only"),
            (lambda s, k: s[:k][::-1] + s[k:], lambda s, k: s[:-k] + s[-k:][::-1]),
            ("mango", 3),
            ("hollow", 4),
            ("rocket", 2),
        ),
        _pair(
            ("short words before long", "long words before short"),
            (
                lambda s: " ".join(sorted(s.split(), key=len)),
                lambda s: " ".join(sorted(s.split(), key=len, reverse=True)),
            ),
            ("sun opal go",),
            ("rain an dot",),
            ("mid a clover",),
        ),
        _pair(
            ("numeric order of colon fields", "lexical order of colon fields"),
            (
                lambda s: ":".join(sorted(s.split(":"), key=int)),
                lambda s: ":".join(sorted(s.split(":"))),
            ),
            ("12:8:31",),
            ("7:50:29",),
            ("15:3:104",),
        ),
        _pair(
            ("advance each triple cyclically", "retreat each triple cyclically"),
            (lambda s: _triples(s, (1, 2, 0)), lambda s: _triples(s, (2, 0, 1))),
            ("canyon",),
            ("falcon",),
            ("jungle",),
        ),
        _pair(
            ("clockwise inward spiral", "counterclockwise inward spiral"),
            (
                lambda s: _permute(s, (0, 1, 2, 5, 8, 7, 6, 3, 4)),
                lambda s: _permute(s, (0, 3, 6, 7, 8, 5, 2, 1, 4)),
            ),
            ("blueprint",),
            ("scarecrow",),
            ("waterfall",),
        ),
        _pair(
            ("exchange word initials", "exchange word endings"),
            (lambda s: _swap_letters(s, 0), lambda s: _swap_letters(s, -1)),
            ("red fin",),
            ("big cat",),
            ("stone path",),
        ),
    )
