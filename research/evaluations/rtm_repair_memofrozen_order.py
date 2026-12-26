"""R7521. Eight position and span pairs, followed by eight reordering pairs."""

from collections import Counter
from itertools import combinations, pairwise
from operator import gt, lt

from rtm_repair_apimemo_text import _pair

_VOWELS = frozenset("aeiou")


def _distance(xs, target, choose):
    return choose(range(len(xs)), key=lambda i: abs(xs[i] - target))


def _step(xs, difference):
    return next(i for i, (a, b) in enumerate(pairwise(xs)) if b - a == difference)


def _change(xs, choose):
    return choose(combinations(range(len(xs)), 2), key=lambda ij: xs[ij[1]] - xs[ij[0]])


def _brackets(s, pos, choose):
    stack, intervals = [], []
    for i, c in enumerate(s):
        if c == "[":
            stack.append(i)
        elif c == "]":
            start = stack.pop()
            if start < pos < i:
                intervals.append((start, i))
    return choose(intervals, key=lambda pair: pair[1] - pair[0])


def _longest(xs, test):
    start = 0
    spans = []
    for i, (a, b) in enumerate(pairwise(xs), 1):
        if not test(a, b):
            spans.append((start, i))
            start = i
    spans.append((start, len(xs)))
    return max(spans, key=lambda pair: pair[1] - pair[0])


def _read(s, indices):
    return "".join(s[i] for i in indices)


def _reverse_subset(s, vowels):
    selected = (c for c in reversed(s) if (c in _VOWELS) == vowels)
    return "".join(next(selected) if (c in _VOWELS) == vowels else c for c in s)


def _frequency(s, descending):
    counts = Counter(s)
    return "".join(sorted(s, key=counts.__getitem__, reverse=descending))


def _tree(s, root_first):
    def visit(i):
        if i >= len(s):
            return ""
        children = visit(2 * i + 1) + visit(2 * i + 2)
        return s[i] + children if root_first else children + s[i]

    return visit(0)


def _move(path, field, first):
    fields = path.split("/")
    fields.remove(field)
    fields.insert(0 if first else len(fields), field)
    return "/".join(fields)


def _scatter(s, order):
    out = [""] * len(s)
    for i, c in zip(order, s, strict=True):
        out[i] = c
    return "".join(out)


def _blocks(xs, descending):
    return [
        v
        for i in range(0, len(xs), 2)
        for v in sorted(xs[i : i + 2], reverse=descending)
    ]


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("nearest sample index", "farthest sample index"),
            (lambda xs, t: _distance(xs, t, min), lambda xs, t: _distance(xs, t, max)),
            ([5, 2, 4, 1, 3, 8], 6),
            ([4, 9, 6, 8, 1, 2], 0),
            ([7, 4, 3, 6, 8, 9], 2),
        ),
        _pair(
            ("first flat step offset", "first positive unit step offset"),
            (lambda xs: _step(xs, 0), lambda xs: _step(xs, 1)),
            ([4, 5, 9, 6, 2, 1, 1],),
            ([7, 1, 2, 9, 3, 3],),
            ([1, 8, 5, 5, 6, 2],),
        ),
        _pair(
            ("maximum forward gain endpoints", "maximum drawdown endpoints"),
            (lambda xs: _change(xs, max), lambda xs: _change(xs, min)),
            ([3, 8, 1, 5],),
            ([9, 7, 2, 8],),
            ([8, 3, 6, 1, 9],),
        ),
        _pair(
            ("row-major flat index to grid", "column-major flat index to grid"),
            (
                lambda i, rows, cols: divmod(i, cols),
                lambda i, rows, cols: (i % rows, i // rows),
            ),
            (7, 3, 4),
            (8, 4, 3),
            (5, 3, 4),
        ),
        _pair(
            ("innermost enclosing brackets", "outermost enclosing brackets"),
            (
                lambda s, pos: _brackets(s, pos, min),
                lambda s, pos: _brackets(s, pos, max),
            ),
            ("x[y[z]w]", 4),
            ("[ab[cx]]", 4),
            ("xx[w[ab]foo]", 5),
        ),
        _pair(
            ("fixed bin endpoints", "centered window endpoints"),
            (
                lambda x, k: (x - x % k, x - x % k + k),
                lambda x, k: (x - k // 2, x + k // 2 + 1),
            ),
            (5, 3),
            (9, 5),
            (13, 7),
        ),
        _pair(
            ("longest ascending interval", "longest descending interval"),
            (lambda xs: _longest(xs, lt), lambda xs: _longest(xs, gt)),
            ([1, 3, 6, 5, 4, 2],),
            ([9, 8, 5, 3, 4, 6],),
            ([8, 1, 6, 5, 4, 3, 2],),
        ),
        _pair(
            ("main grid diagonal", "opposite grid diagonal"),
            (lambda s: _read(s, (0, 4, 8)), lambda s: _read(s, (2, 4, 6))),
            ("buttercup",),
            ("nightfall",),
            ("pineapple",),
        ),
        _pair(
            ("stable vowel partition", "stable consonant partition"),
            (
                lambda s: "".join(sorted(s, key=lambda c: c not in _VOWELS)),
                lambda s: "".join(sorted(s, key=lambda c: c in _VOWELS)),
            ),
            ("wooden",),
            ("lemon",),
            ("pencil",),
        ),
        _pair(
            ("reverse vowel subsequence", "reverse consonant subsequence"),
            (lambda s: _reverse_subset(s, True), lambda s: _reverse_subset(s, False)),
            ("tangerine",),
            ("forest",),
            ("peach",),
        ),
        _pair(
            (
                "order characters by increasing frequency",
                "order characters by decreasing frequency",
            ),
            (lambda s: _frequency(s, False), lambda s: _frequency(s, True)),
            ("ttsssr",),
            ("ecccrr",),
            ("zzijkjj",),
        ),
        _pair(
            ("binary tree preorder", "binary tree postorder"),
            (lambda s: _tree(s, True), lambda s: _tree(s, False)),
            ("thunder",),
            ("whistle",),
            ("origami",),
        ),
        _pair(
            ("shift grid rows by row index", "shift grid columns by column index"),
            (
                lambda s: _read(s, (0, 1, 2, 4, 5, 3, 8, 6, 7)),
                lambda s: _read(s, (0, 4, 8, 3, 7, 2, 6, 1, 5)),
            ),
            ("chocolate",),
            ("pinecones",),
            ("glowworms",),
        ),
        _pair(
            ("move named field to front", "move named field to back"),
            (
                lambda path, field: _move(path, field, True),
                lambda path, field: _move(path, field, False),
            ),
            ("ra/mi/nu/sa", "mi"),
            ("de/po/xi/ma", "xi"),
            ("un/zo/la/me", "zo"),
        ),
        _pair(
            ("gather letters by source index", "scatter letters by target index"),
            (_read, _scatter),
            ("dog", [1, 2, 0]),
            ("pear", [2, 0, 3, 1]),
            ("mural", [4, 2, 0, 1, 3]),
        ),
        _pair(
            ("sort two-element blocks ascending", "sort two-element blocks descending"),
            (lambda xs: _blocks(xs, False), lambda xs: _blocks(xs, True)),
            ([6, 2, 3, 8],),
            ([1, 5, 9, 4],),
            ([7, 3, 2, 5],),
        ),
    )
