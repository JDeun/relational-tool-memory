"""R7566. Equal-width position and reordering contrasts on unseen arguments."""

from collections import deque
from itertools import combinations
from operator import add, mul

from rtm_repair_apimemo_text import _pair


def _span(s, distinct):
    def allowed(start, stop):
        part = s[start:stop]
        return len(set(part)) == len(part) if distinct else len(set(part)) <= 2

    spans = ((i, j) for i, j in combinations(range(len(s) + 1), 2) if allowed(i, j))
    return max(spans, key=lambda ij: ij[1] - ij[0])


def _progression(s, geometric):
    for i in range(len(s) - 2):
        a, b, c = map(int, s[i : i + 3])
        matches = (a * c == b * b) if geometric else (a + c == 2 * b)
        if matches:
            return i
    raise ValueError("No qualifying triple")


def _box(s, marker, choose):
    points = [divmod(i, 3) for i, c in enumerate(s) if c == marker]
    return tuple(map(choose, zip(*points, strict=True)))


def _overlap(a, b):
    return max(n for n in range(min(len(a), len(b)) + 1) if a.endswith(b[:n]))


def _aligned(a, b, equal):
    spans = []
    start = 0
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        if (x == y) != equal:
            spans.append((start, i))
            start = i + 1
    spans.append((start, len(a)))
    return max(spans, key=lambda ij: ij[1] - ij[0])


def _walk(steps, dx, dy):
    x = y = 4
    for step in steps:
        if step == "L":
            dx, dy = -dy, dx
        elif step == "R":
            dx, dy = dy, -dx
        else:
            x += dx
            y += dy
    return x, y


def _complete(s, reverse):
    seen = set()
    indices = range(len(s))
    for i in reversed(indices) if reverse else indices:
        seen.add(s[i])
        if len(seen) == 3:
            return i
    raise ValueError("Expected three colors")


def _partial(xs, parity):
    values = xs.copy()
    values[parity::2] = sorted(xs[parity::2])
    return values


def _swap(s, a, b, position):
    i, j = position(s, a), position(s, b)
    chars = list(s)
    chars[i], chars[j] = chars[j], chars[i]
    return "".join(chars)


def _words(s, vowels):
    def score(word):
        return sum(c in "aeiou" for c in word) if vowels else len(set(word))

    return " ".join(sorted(s.split(), key=score))


def _outward(s, right):
    n = len(s) // 2
    sides = s[:n][::-1], s[n:]
    if right:
        sides = sides[::-1]
    return "".join(a + b for a, b in zip(*sides, strict=True))


def _grid(s, columns):
    values = list(s)
    for i in range(3):
        band = slice(i, None, 3) if columns else slice(3 * i, 3 * i + 3)
        values[band] = sorted(values[band])
    return "".join(values)


def _queue(s, commands, front):
    q = deque()
    for letter, code in zip(s, commands, strict=True):
        push = q.appendleft if code == front else q.append
        push(letter)
    return "".join(q)


def _neighbor_rank(xs, combine):
    order = sorted(range(len(xs)), key=lambda i: combine(xs[i], xs[(i + 1) % len(xs)]))
    return [xs[i] for i in order]


def _codes(s, column):
    codes = [list(field) for field in s.split(";")]
    values = sorted(code[column] for code in codes)
    for code, value in zip(codes, values, strict=True):
        code[column] = value
    return ";".join("".join(code) for code in codes)


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("longest span without repeats", "longest span with at most two symbols"),
            (lambda s: _span(s, True), lambda s: _span(s, False)),
            ("abcdeee",),
            ("wwwxyyz",),
            ("abccdde",),
        ),
        _pair(
            ("first arithmetic triple index", "first geometric triple index"),
            (lambda s: _progression(s, False), lambda s: _progression(s, True)),
            ("246531393",),
            ("672465248",),
            ("824875319",),
        ),
        _pair(
            ("upper left of marker bounding box", "lower right of marker bounding box"),
            (lambda s, x: _box(s, x, min), lambda s, x: _box(s, x, max)),
            ("132564593", "3"),
            ("406592851", "5"),
            ("637286109", "6"),
        ),
        _pair(
            (
                "forward suffix-prefix overlap length",
                "backward suffix-prefix overlap length",
            ),
            (_overlap, lambda a, b: _overlap(b, a)),
            ("kabcdefg", "abcdefgz"),
            ("abcdeqrs", "eqrsjkla"),
            ("orangesx", "sxorange"),
        ),
        _pair(
            ("longest aligned equal span", "longest aligned unequal span"),
            (lambda a, b: _aligned(a, b, True), lambda a, b: _aligned(a, b, False)),
            ("sampled", "samewax"),
            ("science", "sapenca"),
            ("battery", "cattlez"),
        ),
        _pair(
            ("turtle destination facing east", "turtle destination facing north"),
            (lambda s: _walk(s, 1, 0), lambda s: _walk(s, 0, 1)),
            ("FFLFRF",),
            ("FRFFRF",),
            ("LFFLFR",),
        ),
        _pair(
            ("one character per column", "one character per consecutive pair"),
            (
                lambda s, bits: "".join(s[i + 4 * int(c)] for i, c in enumerate(bits)),
                lambda s, bits: "".join(s[2 * i + int(c)] for i, c in enumerate(bits)),
            ),
            ("notebook", "0110"),
            ("campfire", "1100"),
            ("windmill", "0011"),
        ),
        _pair(
            (
                "forward color collection completion",
                "backward color collection completion",
            ),
            (lambda s: _complete(s, False), lambda s: _complete(s, True)),
            ("rgbgrrbrg",),
            ("bbrbgbgrr",),
            ("grgrgggbg",),
        ),
        _pair(
            ("sort only even indices", "sort only odd indices"),
            (lambda xs: _partial(xs, 0), lambda xs: _partial(xs, 1)),
            ([7, 6, 2, 1, 5],),
            ([8, 5, 3, 4, 2],),
            ([4, 9, 5, 2, 1],),
        ),
        _pair(
            (
                "exchange first occurrences of two symbols",
                "exchange last occurrences of two symbols",
            ),
            (
                lambda s, a, b: _swap(s, a, b, str.index),
                lambda s, a, b: _swap(s, a, b, str.rindex),
            ),
            ("bananas", "a", "n"),
            ("coconut", "c", "o"),
            ("reorder", "r", "e"),
        ),
        _pair(
            ("rank words by distinct letters", "rank words by vowel count"),
            (lambda s: _words(s, False), lambda s: _words(s, True)),
            ("eel mint sky",),
            ("inn road gym",),
            ("ink noon shy",),
        ),
        _pair(
            ("read outward left center first", "read outward right center first"),
            (lambda s: _outward(s, False), lambda s: _outward(s, True)),
            ("candle",),
            ("sailor",),
            ("garden",),
        ),
        _pair(
            ("sort each grid row", "sort each grid column"),
            (lambda s: _grid(s, False), lambda s: _grid(s, True)),
            ("honeycomb",),
            ("firetruck",),
            ("afterglow",),
        ),
        _pair(
            ("deque prepend on zero", "deque prepend on one"),
            (
                lambda s, codes: _queue(s, codes, "0"),
                lambda s, codes: _queue(s, codes, "1"),
            ),
            ("hazel", "01001"),
            ("steam", "11010"),
            ("spice", "10011"),
        ),
        _pair(
            ("rank by circular neighbor sum", "rank by circular neighbor product"),
            (lambda xs: _neighbor_rank(xs, add), lambda xs: _neighbor_rank(xs, mul)),
            ([1, 9, 3, 4],),
            ([2, 8, 6, 3],),
            ([5, 3, 1, 9],),
        ),
        _pair(
            ("sort labels keeping codes fixed", "sort codes keeping labels fixed"),
            (lambda s: _codes(s, 0), lambda s: _codes(s, 1)),
            ("k4;e9;m1",),
            ("v3;a1;r5",),
            ("c7;y8;d2",),
        ),
    )
