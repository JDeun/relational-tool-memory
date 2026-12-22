"""R7566. Matched-width numerical and structured operations on unseen inputs."""

from datetime import date
from statistics import median, quantiles

from rtm_repair_memobind_numeric import _pair


def _dice(sides, target, keep):
    return sum(
        keep(a + b, target) for a in range(1, sides + 1) for b in range(1, sides + 1)
    )


def _iqr(xs):
    low, _, high = quantiles(xs, method="inclusive")
    return int(high - low)


def _mad(xs):
    center = median(xs)
    return median(abs(x - center) for x in xs)


def _week(s):
    y, w, _ = date.fromisoformat(s).isocalendar()
    return f"{y}-W{w:02}"


def _ordinal(s):
    day = date.fromisoformat(s)
    return f"{day.year}-{(day - date(day.year, 1, 1)).days + 1:03}"


def _suffix(stem, ending):
    stem = stem.removesuffix("e")
    return stem + ending


def _fill(s, select):
    letters = s.replace("?", "")
    return s.replace("?", select(letters, key=letters.count))


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("tetrahedral stack size", lambda n: n * (n + 1) * (n + 2) // 6),
            ("square pyramid stack size", lambda n: n * (n + 1) * (2 * n + 1) // 6),
            (13,),
            (22,),
            (25,),
        ),
        _pair(
            (
                "two dice totals at most target",
                lambda n, t: _dice(n, t, lambda x, y: x <= y),
            ),
            (
                "two dice totals at least target",
                lambda n, t: _dice(n, t, lambda x, y: x >= y),
            ),
            (7, 7),
            (8, 8),
            (9, 11),
        ),
        _pair(
            ("queue members admitted in timed batches", lambda n, r, t: min(n, r * t)),
            (
                "queue members still waiting after batches",
                lambda n, r, t: max(0, n - r * t),
            ),
            (175, 23, 4),
            (188, 15, 6),
            (147, 22, 3),
        ),
        _pair(
            ("inclusive interquartile spread", _iqr),
            ("median absolute deviation", _mad),
            ([66, 28, 70, 11, 43],),
            ([8, 37, 19, 41, 73],),
            ([58, 76, 1, 90, 26],),
        ),
        _pair(
            (
                "HSL lightness in byte units",
                lambda r, g, b: (max(r, g, b) + min(r, g, b)) // 2,
            ),
            ("HSI intensity in byte units", lambda r, g, b: (r + g + b) // 3),
            (110, 172, 204),
            (205, 148, 121),
            (99, 231, 222),
        ),
        _pair(
            ("rear sprocket turns from crank turns", lambda n, f, r: n * f // r),
            ("crank turns from rear sprocket turns", lambda n, f, r: n * r // f),
            (600, 25, 20),
            (420, 14, 21),
            (324, 24, 18),
        ),
        _pair(
            (
                "graduated volume charge",
                lambda n, k, a, b: min(n, k) * a + max(0, n - k) * b,
            ),
            ("whole volume tier charge", lambda n, k, a, b: n * (a if n <= k else b)),
            (125, 80, 6, 4),
            (160, 42, 3, 5),
            (142, 90, 4, 6),
        ),
        _pair(
            ("terminal nodes in perfect branching tree", lambda k, d: k**d),
            (
                "internal nodes in perfect branching tree",
                lambda k, d: (k**d - 1) // (k - 1),
            ),
            (2, 9),
            (3, 7),
            (3, 6),
        ),
        _pair(
            ("ISO week label", _week),
            ("ordinal calendar label", _ordinal),
            ("2020-12-31",),
            ("2024-01-04",),
            ("2022-01-02",),
        ),
        _pair(
            ("horizontal affine shear", lambda x, y, k: (x + k * y, y)),
            ("vertical affine shear", lambda x, y, k: (x, y + k * x)),
            (11, 14, 2),
            (16, 20, 3),
            (15, 18, 4),
        ),
        _pair(
            ("regular agent noun", lambda s: _suffix(s, "er")),
            ("regular past tense", lambda s: _suffix(s, "ed")),
            ("trade",),
            ("print",),
            ("dance",),
        ),
        _pair(
            (
                "uppercase tally by letter",
                lambda s: {c: s.count(c.upper()) for c in "ab"},
            ),
            ("lowercase tally by letter", lambda s: {c: s.count(c) for c in "ab"}),
            ("AAbbbB",),
            ("AAAbbbBb",),
            ("aaaaABBBB",),
        ),
        _pair(
            ("fill gaps with the most frequent letter", lambda s: _fill(s, max)),
            ("fill gaps with the least frequent letter", lambda s: _fill(s, min)),
            ("cab?baa",),
            ("ill?kli",),
            ("m?syssm",),
        ),
        _pair(
            (
                "dimensions of two side by side boxes",
                lambda w, h, u, v: (w + u, max(h, v)),
            ),
            ("dimensions of two stacked boxes", lambda w, h, u, v: (max(w, u), h + v)),
            (16, 12, 20, 14),
            (18, 28, 32, 10),
            (23, 17, 15, 26),
        ),
        _pair(
            ("positive half wave rectification", lambda xs: [max(x, 0) for x in xs]),
            ("negative half wave magnitude", lambda xs: [max(-x, 0) for x in xs]),
            ([-1, 4, -8, 2],),
            ([3, -6, -5, 7],),
            ([5, 2, -7, -3],),
        ),
        _pair(
            (
                "net contents label excluding both packages",
                lambda full, box, wrap: f"{full - box - wrap} g",
            ),
            (
                "packed contents label excluding outer box",
                lambda full, box, wrap: f"{full - box} g",
            ),
            (875, 126, 34),
            (562, 83, 19),
            (947, 155, 53),
        ),
    )
