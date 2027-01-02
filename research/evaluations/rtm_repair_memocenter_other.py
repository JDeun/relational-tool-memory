"""R7551. Non-positional pairs with equally long candidate representations."""

from datetime import date, timedelta
from decimal import ROUND_HALF_EVEN, ROUND_HALF_UP, Decimal
from fractions import Fraction

from rtm_repair_memobind_numeric import _pair


def _business_day(s, step):
    day = date.fromisoformat(s)
    while day.weekday() >= 5:
        day += timedelta(days=step)
    return day.isoformat()


def _bills(total, large, small):
    return [
        (n, (total - n * large) // small)
        for n in range(total // large + 1)
        if (total - n * large) % small == 0
    ]


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            (
                "round halfway away from zero",
                lambda x: int(Decimal(x).to_integral_value(rounding=ROUND_HALF_UP)),
            ),
            (
                "round halfway toward even",
                lambda x: int(Decimal(x).to_integral_value(rounding=ROUND_HALF_EVEN)),
            ),
            (14.5,),
            (-28.5,),
            (38.5,),
        ),
        _pair(
            ("annulus area in units of pi", lambda outer, inner: outer**2 - inner**2),
            ("hole area in units of pi", lambda outer, inner: inner**2),
            (26, 19),
            (29, 18),
            (31, 21),
        ),
        _pair(
            (
                "Simpson integral over a unit interval",
                lambda a, b, c: (a + 4 * b + c) // 6,
            ),
            (
                "two trapezoids over a unit interval",
                lambda a, b, c: (a + 2 * b + c) // 4,
            ),
            (28, 52, 40),
            (77, 35, 53),
            (57, 83, 61),
        ),
        _pair(
            (
                "one success per ten thousand independent pairs",
                lambda a, b: a * (100 - b) + b * (100 - a),
            ),
            (
                "zero successes per ten thousand independent pairs",
                lambda a, b: (100 - a) * (100 - b),
            ),
            (23, 31),
            (66, 49),
            (42, 27),
        ),
        _pair(
            ("coordinate on periodic strip", lambda x, w: x % w),
            ("coordinate on reflecting strip", lambda x, w: w - abs(x % (2 * w) - w)),
            (127, 94),
            (142, 77),
            (166, 92),
        ),
        _pair(
            ("colorings with exactly one blue block", lambda n, k: n * k ** (n - 1)),
            ("colorings with no blue blocks", lambda n, k: k**n),
            (4, 5),
            (5, 4),
            (4, 8),
        ),
        _pair(
            (
                "free bytes from decimal kilobytes minus used bytes",
                lambda size, used: 1000 * size - used,
            ),
            (
                "free bytes from kibibytes minus used bytes",
                lambda size, used: 1024 * size - used,
            ),
            (34, 721),
            (81, 945),
            (57, 283),
        ),
        _pair(
            ("real part of a complex product", lambda a, b, c, d: a * c - b * d),
            ("imaginary part of a complex product", lambda a, b, c, d: a * d + b * c),
            (17, 5, 13, 4),
            (15, 7, 12, 8),
            (21, 9, 14, 6),
        ),
        _pair(
            ("grouped decimal with period radix", lambda n: f"{n:,.2f}"),
            (
                "grouped decimal with comma radix",
                lambda n: f"{n:,.2f}".translate(str.maketrans(".,", ",.")),
            ),
            (1278.25,),
            (5403.75,),
            (3781.5,),
        ),
        _pair(
            (
                "reduced sum of two fractions",
                lambda a, b, c, d: str(Fraction(a, b) + Fraction(c, d)),
            ),
            (
                "reduced difference of two fractions",
                lambda a, b, c, d: str(Fraction(a, b) - Fraction(c, d)),
            ),
            (5, 2, 3, 5),
            (7, 3, 1, 4),
            (9, 4, 2, 7),
        ),
        _pair(
            ("reflection across vertical axis", lambda x, y: (-x, y)),
            ("reflection across horizontal axis", lambda x, y: (x, -y)),
            (12, 8),
            (-5, -24),
            (31, 7),
        ),
        _pair(
            (
                "weekend date rolled to preceding weekday",
                lambda s: _business_day(s, -1),
            ),
            ("weekend date rolled to following weekday", lambda s: _business_day(s, 1)),
            ("2024-03-02",),
            ("2023-12-31",),
            ("2025-01-18",),
        ),
        _pair(
            (
                "blend gray levels halfway with white",
                lambda xs: [(x + 100) // 2 for x in xs],
            ),
            ("blend gray levels halfway with black", lambda xs: [x // 2 for x in xs]),
            ([42, 68, 20],),
            ([56, 32, 72],),
            ([94, 84, 26],),
        ),
        _pair(
            (
                "quarter label for January fiscal start",
                lambda y, m: f"{y}Q{(m - 1) // 3 + 1}",
            ),
            (
                "quarter label for July fiscal start by end year",
                lambda y, m: f"{y + (m > 6)}Q{(m + 5) % 12 // 3 + 1}",
            ),
            (2026, 3),
            (2022, 9),
            (2018, 11),
        ),
        _pair(
            (
                "league points with three for a win",
                lambda s: [{"W": 3, "D": 1, "L": 0}[c] for c in s],
            ),
            (
                "league points with two for a win",
                lambda s: [{"W": 2, "D": 1, "L": 0}[c] for c in s],
            ),
            ("WWDL",),
            ("LDWL",),
            ("WDWD",),
        ),
        _pair(
            (
                "exact change using the most large bills",
                lambda *args: max(_bills(*args)),
            ),
            (
                "exact change using the fewest large bills",
                lambda *args: min(_bills(*args)),
            ),
            (17, 5, 2),
            (19, 5, 2),
            (21, 5, 2),
        ),
    )
