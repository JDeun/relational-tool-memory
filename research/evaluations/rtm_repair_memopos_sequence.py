"""R7488. Eight location pairs followed by eight field reordering pairs."""

import re
from itertools import accumulate

from rtm_repair_apimemo_text import _pair


def _longest_run(s):
    return max(re.finditer(r"(.)\1*", s), key=lambda match: len(match[0]))


def _first_crossing(values, threshold):
    return next(i for i, value in enumerate(values) if value >= threshold)


def _positions(a, b, match):
    return tuple(
        i for i, (x, y) in enumerate(zip(a, b, strict=True)) if (x == y) == match
    )


def _longest_span(s, pattern):
    return max(re.finditer(pattern, s), key=lambda match: len(match[0])).span()


def _fields(s, order):
    parts = s.split("|")
    return "|".join(parts[i] for i in order)


def _quartets(s, order):
    return "".join(s[i + j] for i in range(0, len(s), 4) for j in order)


def _columns(s, width):
    return "".join(s[i::width] for i in range(width))


def _fold(xs):
    return [xs[i // 2] if i % 2 == 0 else xs[-1 - i // 2] for i in range(len(xs))]


def _exchange(s, keys):
    (k, v), (p, q) = (field.split("=") for field in s.split(";"))
    return f"{p}={v};{k}={q}" if keys else f"{k}={q};{p}={v}"


def entries() -> tuple:
    return (
        _pair(
            ("minimum element index", "maximum element index"),
            (lambda xs: xs.index(min(xs)), lambda xs: xs.index(max(xs))),
            ([1, 4, 6, 3, 8, 9],),
            ([6, 9, 3, 7, 1, 4],),
            ([6, 5, 1, 9, 4, 8],),
        ),
        _pair(
            ("first digit index", "first capital index"),
            (
                lambda s: re.search("[0-9]", s).start(),
                lambda s: re.search("[A-Z]", s).start(),
            ),
            ("a6beDg",),
            ("Dkayg7",),
            ("neM3ed",),
        ),
        _pair(
            ("start of longest repeated run", "exclusive end of longest repeated run"),
            (lambda s: _longest_run(s).start(), lambda s: _longest_run(s).end()),
            ("sscab",),
            ("adddk",),
            ("xyzuuu",),
        ),
        _pair(
            ("first cumulative threshold index", "first individual threshold index"),
            (lambda xs, k: _first_crossing(accumulate(xs), k), _first_crossing),
            ([3, 2, 1, 4, 7], 5),
            ([1, 1, 4, 2, 3, 8], 6),
            ([1, 2, 2, 3, 2, 4, 9], 8),
        ),
        _pair(
            ("matching character positions", "mismatching character positions"),
            (lambda a, b: _positions(a, b, True), lambda a, b: _positions(a, b, False)),
            ("mice", "milk"),
            ("code", "cuda"),
            ("lost", "boss"),
        ),
        _pair(
            ("word start indices", "word final indices"),
            (
                lambda s: [m.start() for m in re.finditer(r"\S+", s)],
                lambda s: [m.end() - 1 for m in re.finditer(r"\S+", s)],
            ),
            ("bed up",),
            ("an owl",),
            ("fresh air",),
        ),
        _pair(
            ("window before pivot", "window after pivot"),
            (lambda s, i, k: s[i - k : i], lambda s, i, k: s[i + 1 : i + 1 + k]),
            ("wildhoneys", 4, 2),
            ("crosswalk", 5, 3),
            ("butterfly", 3, 3),
        ),
        _pair(
            ("longest vowel span indices", "longest consonant span indices"),
            (
                lambda s: _longest_span(s, "[aeiou]+"),
                lambda s: _longest_span(s, "[^aeiou]+"),
            ),
            ("stream",),
            ("braid",),
            ("queueing",),
        ),
        _pair(
            ("exchange first two pipe fields", "exchange last two pipe fields"),
            (lambda s: _fields(s, (1, 0, 2)), lambda s: _fields(s, (0, 2, 1))),
            ("red|owl|tea",),
            ("sky|fox|elm",),
            ("oak|bee|dry",),
        ),
        _pair(
            ("clockwise matrix turn", "counterclockwise matrix turn"),
            (
                lambda grid: [list(row) for row in zip(*grid[::-1], strict=True)],
                lambda grid: [list(row) for row in zip(*grid, strict=True)][::-1],
            ),
            ([[1, 2], [3, 4]],),
            ([[5, 7], [2, 8]],),
            ([[6, 3], [9, 0]],),
        ),
        _pair(
            ("order words by initial", "order words by final"),
            (
                lambda s: " ".join(sorted(s.split(), key=lambda w: w[0])),
                lambda s: " ".join(sorted(s.split(), key=lambda w: w[-1])),
            ),
            ("bat eel cup",),
            ("sun red oak",),
            ("wig toy ram",),
        ),
        _pair(
            ("swap neighboring character pairs", "swap centers of character quartets"),
            (
                lambda s: _quartets(s, (1, 0, 3, 2)),
                lambda s: _quartets(s, (0, 2, 1, 3)),
            ),
            ("abcdefgh",),
            ("parkland",),
            ("snowbird",),
        ),
        _pair(
            ("stable even values first", "stable nonnegative values first"),
            (
                lambda xs: sorted(xs, key=lambda x: x % 2),
                lambda xs: sorted(xs, key=lambda x: x < 0),
            ),
            ([3, -2, 4, -1],),
            ([-5, 2, -6, 1],),
            ([7, -4, -3, 2],),
        ),
        _pair(
            ("read three columns vertically", "read two columns vertically"),
            (lambda s: _columns(s, 3), lambda s: _columns(s, 2)),
            ("violet",),
            ("sunray",),
            ("planet",),
        ),
        _pair(
            ("alternate ends starting left", "alternate ends starting right"),
            (_fold, lambda xs: _fold(xs[::-1])),
            ([1, 4, 7, 8, 3],),
            ([2, 6, 1, 9, 5],),
            ([4, 3, 5, 2, 8],),
        ),
        _pair(
            ("swap assignment labels", "swap assigned values"),
            (lambda s: _exchange(s, True), lambda s: _exchange(s, False)),
            ("a=8;b=2",),
            ("r=19;u=4",),
            ("m=6;n=30",),
        ),
    )
