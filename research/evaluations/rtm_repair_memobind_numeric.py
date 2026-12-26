"""Fresh anonymous numeric and collection operations for R7475."""

from itertools import accumulate, pairwise
from operator import gt, lt


def _pair(left, right, *calls):
    name_a, first = left
    name_b, second = right
    rows = []
    for args in calls:
        a, b = first(*args), second(*args)
        if type(a) is not type(b) or a == b:
            raise ValueError("Expected distinct outcomes of the same type")
        rows.append((repr(args), repr(a), repr(b)))
    return name_a, name_b, *rows


def _fib(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a


def _convolve(a, b):
    return [a[0] * b[0], a[1] * b[0] + a[0] * b[1], a[1] * b[1]]


def _extrema(xs, test):
    return [
        i
        for i in range(1, len(xs) - 1)
        if test(xs[i], xs[i - 1]) and test(xs[i], xs[i + 1])
    ]


def entries() -> tuple:
    return (
        _pair(
            ("rectangle interior lattice points", lambda w, h: (w - 1) * (h - 1)),
            ("rectangle perimeter", lambda w, h: 2 * (w + h)),
            (4, 7),
            (3, 9),
            (6, 4),
        ),
        _pair(
            ("matrix determinant", lambda a, b: a[0] * b[1] - a[1] * b[0]),
            ("matrix trace", lambda a, b: a[0] + b[1]),
            ([2, 1], [3, 4]),
            ([3, 4], [2, 1]),
            ([5, 2], [3, 6]),
        ),
        _pair(
            ("Manhattan norm", lambda xs: sum(map(abs, xs))),
            ("squared Euclidean norm", lambda xs: sum(x * x for x in xs)),
            ([2, -3, 1],),
            ([0, 4, -4],),
            ([-1, -2, 2],),
        ),
        _pair(
            ("decimal digit sum", lambda x: sum(map(int, str(x)))),
            ("decimal digit range", lambda x: int(max(str(x))) - int(min(str(x)))),
            (482,),
            (203,),
            (592,),
        ),
        _pair(
            ("dot product", lambda a, b: sum(x * y for x, y in zip(a, b, strict=True))),
            (
                "squared error",
                lambda a, b: sum((x - y) ** 2 for x, y in zip(a, b, strict=True)),
            ),
            ([1, 3], [2, 5]),
            ([4, 2], [1, 4]),
            ([3, 5], [-1, 2]),
        ),
        _pair(
            ("quadratic value", lambda a, b, c, x: (a * x + b) * x + c),
            ("quadratic derivative", lambda a, b, c, x: 2 * a * x + b),
            (2, 1, 3, 2),
            (1, -2, 5, 3),
            (3, 2, -2, -2),
        ),
        _pair(
            ("arithmetic progression term", lambda a, d, n: a + n * d),
            ("geometric progression term", lambda a, r, n: a * r**n),
            (3, 2, 4),
            (4, 3, 3),
            (2, 5, 2),
        ),
        _pair(
            ("Fibonacci number", _fib),
            ("triangular number", lambda n: n * (n + 1) // 2),
            (6,),
            (7,),
            (11,),
        ),
        _pair(
            ("inclusive prefix sums", lambda xs: list(accumulate(xs))),
            (
                "first differences from zero",
                lambda xs: [b - a for a, b in pairwise([0, *xs])],
            ),
            ([3, 5, 2],),
            ([6, 2, 9],),
            ([1, -3, 4],),
        ),
        _pair(
            ("insert at index", lambda xs, i, v: [*xs[:i], v, *xs[i:]]),
            ("replace at index", lambda xs, i, v: [*xs[:i], v, *xs[i + 1 :]]),
            ([2, 3, 5], 1, 8),
            ([4, 7, 1], 2, 9),
            ([8, 0, 6], 0, 7),
        ),
        _pair(
            ("inverse permutation", lambda p: [p.index(i) for i in range(len(p))]),
            ("permutation composed twice", lambda p: [p[i] for i in p]),
            ([1, 3, 0, 2],),
            ([1, 2, 3, 0],),
            ([2, 3, 1, 0],),
        ),
        _pair(
            ("matrix row totals", lambda a, b: [sum(a), sum(b)]),
            (
                "matrix column totals",
                lambda a, b: [x + y for x, y in zip(a, b, strict=True)],
            ),
            ([2, 7], [3, 5]),
            ([4, 0], [8, 1]),
            ([6, 3], [1, 2]),
        ),
        _pair(
            ("full two-tap convolution", _convolve),
            ("full two-tap cross-correlation", lambda a, b: _convolve(a, b[::-1])),
            ([1, 4], [2, 3]),
            ([2, 5], [3, 1]),
            ([3, 2], [5, 4]),
        ),
        _pair(
            ("symmetric clipping", lambda xs, k: [min(k, max(-k, x)) for x in xs]),
            (
                "soft thresholding",
                lambda xs, k: [max(x - k, 0) + min(x + k, 0) for x in xs],
            ),
            ([-5, 1, 7], 3),
            ([6, 0, -3], 2),
            ([1, -7, 4], 4),
        ),
        _pair(
            ("strict trough positions", lambda xs: _extrema(xs, lt)),
            ("strict peak positions", lambda xs: _extrema(xs, gt)),
            ([1, 5, 2, 6, 9],),
            ([6, 2, 4, 5, 0, 3],),
            ([2, 5, 3, 6, 1, 7],),
        ),
        _pair(
            ("forward correspondence", lambda a, b: dict(zip(a, b, strict=True))),
            ("inverse correspondence", lambda a, b: dict(zip(b, a, strict=True))),
            ([1, 3], [7, 6]),
            ([2, 8], [0, 5]),
            ([9, 6], [3, 4]),
        ),
    )
