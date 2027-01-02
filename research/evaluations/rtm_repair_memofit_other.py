"""R7596. Matched-width non-positional calculations and structured operations."""

from math import isqrt, lcm

from rtm_repair_memobind_numeric import _pair


def _closed(days, p, q):
    return days // p + days // q - days // lcm(p, q)


def _moves(cells, knight):
    steps = [
        (x, y)
        for x in range(-2, 3)
        for y in range(-2, 3)
        if (abs(x * y) == 2 if knight else max(abs(x), abs(y)) == 1)
    ]
    return [sum(0 <= a + x < 8 and 0 <= b + y < 8 for x, y in steps) for a, b in cells]


def _quotes(xs, ys, choose):
    return [choose(x, y) for x, y in zip(xs, ys, strict=True)]


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            (
                "ordinary classification percent",
                lambda tp, fn, tn, fp: 100 * (tp + tn) // (tp + fn + tn + fp),
            ),
            (
                "class balanced classification percent",
                lambda tp, fn, tn, fp: 50 * tp // (tp + fn) + 50 * tn // (tn + fp),
            ),
            (36, 4, 42, 18),
            (10, 10, 72, 8),
            (48, 12, 20, 20),
        ),
        _pair(
            ("monochrome bitmap bytes with byte rows", lambda w, h: h * ((w + 7) // 8)),
            (
                "monochrome bitmap bytes with four byte rows",
                lambda w, h: 4 * h * ((w + 31) // 32),
            ),
            (37, 22),
            (54, 18),
            (81, 47),
        ),
        _pair(
            ("proper colorings of a path", lambda n, k: k * (k - 1) ** (n - 1)),
            (
                "proper colorings of a cycle",
                lambda n, k: (k - 1) ** n + (-1) ** n * (k - 1),
            ),
            (5, 5),
            (6, 6),
            (5, 8),
        ),
        _pair(
            ("minutes to fill with drain shut", lambda v, p, q: v // p),
            ("minutes to fill with drain open", lambda v, p, q: v // (p - q)),
            (960, 20, 5),
            (936, 18, 5),
            (1176, 21, 7),
        ),
        _pair(
            (
                "smallest distance between uncertain readings",
                lambda x, r, y, s: max(0, abs(x - y) - r - s),
            ),
            (
                "largest distance between uncertain readings",
                lambda x, r, y, s: abs(x - y) + r + s,
            ),
            (210, 17, 52, 11),
            (67, 14, 354, 23),
            (595, 24, 741, 15),
        ),
        _pair(
            (
                "unit cubes painted on exactly one face",
                lambda a, b, c: (
                    2 * ((a - 2) * (b - 2) + (b - 2) * (c - 2) + (a - 2) * (c - 2))
                ),
            ),
            (
                "unit cubes painted on exactly two faces",
                lambda a, b, c: 4 * (a + b + c - 6),
            ),
            (14, 12, 9),
            (12, 12, 12),
            (15, 11, 6),
        ),
        _pair(
            (
                "mean level of a unipolar pulse train",
                lambda peak, duty: peak * duty // 100,
            ),
            (
                "RMS level of a unipolar pulse train",
                lambda peak, duty: isqrt(peak**2 * duty // 100),
            ),
            (152, 25),
            (200, 81),
            (325, 64),
        ),
        _pair(
            ("days closed under either maintenance cycle", _closed),
            (
                "days open under both maintenance cycles",
                lambda n, p, q: n - _closed(n, p, q),
            ),
            (93, 4, 6),
            (91, 4, 7),
            (99, 3, 8),
        ),
        _pair(
            (
                "word starting with given letter",
                lambda a, b, k: a if a.startswith(k) else b,
            ),
            (
                "word ending with given letter",
                lambda a, b, k: a if a.endswith(k) else b,
            ),
            ("red", "dog", "d"),
            ("arc", "tea", "a"),
            ("bud", "rib", "b"),
        ),
        _pair(
            (
                "fee split equally between two workers",
                lambda n, a, b: (n // 2, n - n // 2),
            ),
            (
                "fee split by hours worked",
                lambda n, a, b: (n * a // (a + b), n * b // (a + b)),
            ),
            (360, 2, 3),
            (700, 4, 3),
            (540, 5, 4),
        ),
        _pair(
            (
                "contact sheet capacity without rotation",
                lambda w, h, x, y: f"{w // x}x{h // y}",
            ),
            (
                "contact sheet capacity with rotated prints",
                lambda w, h, x, y: f"{w // y}x{h // x}",
            ),
            (60, 48, 9, 7),
            (74, 64, 8, 11),
            (65, 53, 10, 14),
        ),
        _pair(
            ("empty chessboard king move counts", lambda cells: _moves(cells, False)),
            ("empty chessboard knight move counts", lambda cells: _moves(cells, True)),
            ([(0, 0), (1, 1), (3, 3)],),
            ([(0, 3), (3, 0), (1, 2)],),
            ([(2, 5), (0, 1), (1, 7)],),
        ),
        _pair(
            ("least quoted price per product", lambda a, b: _quotes(a, b, min)),
            ("highest quoted price per product", lambda a, b: _quotes(a, b, max)),
            ([82, 71, 45], [77, 65, 51]),
            ([28, 34, 56], [42, 37, 48]),
            ([36, 18, 99], [31, 64, 57]),
        ),
        _pair(
            (
                "rectangle diagonal intersection",
                lambda x, y, w, h: (x + w // 2, y + h // 2),
            ),
            ("rectangle corner across the diagonal", lambda x, y, w, h: (x + w, y + h)),
            (26, 39, 28, 12),
            (11, 64, 40, 22),
            (37, 21, 14, 18),
        ),
        _pair(
            (
                "square tiles across usable floor in whole tiles",
                lambda width, gap, tile: f"{(width + gap) // (tile + gap)} pcs",
            ),
            (
                "square tiles to cover width including final cut",
                lambda width, gap, tile: (
                    f"{(width + gap + tile + gap - 1) // (tile + gap)} pcs"
                ),
            ),
            (483, 2, 20),
            (757, 3, 21),
            (885, 1, 24),
        ),
        _pair(
            (
                "rounded distance label in yards",
                lambda mm: f"{(10 * mm + 4572) // 9144} yd",
            ),
            (
                "rounded distance label in feet",
                lambda mm: f"{(10 * mm + 1524) // 3048} ft",
            ),
            (17100,),
            (24500,),
            (28300,),
        ),
    )
