"""R7503. Control operations independent of index and order reconstruction."""

import math
import re
from collections import Counter
from datetime import date, time

from rtm_repair_memobind_numeric import _pair

_WEEKDAYS = (
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
)
_MONTHS = (
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
)


def _divisors(n):
    return [k for k in range(1, n + 1) if n % k == 0]


def _duration(n, base):
    blocks, rest = divmod(n, 60)
    units, middle = divmod(blocks, base)
    return units, middle, rest


def _plural(noun):
    if noun.endswith(("s", "x", "z", "ch", "sh")):
        return noun + "es"
    if noun.endswith("y") and not noun.endswith(("ay", "ey", "iy", "oy", "uy")):
        return noun.removesuffix("y") + "ies"
    return noun + "s"


def _civil(clock):
    t = time.fromisoformat(clock)
    period = "AM" if t.hour < 12 else "PM"
    return f"{t.hour % 12 or 12}:{t.minute:02d} {period}"


def entries() -> tuple:
    """Return eight numeric and eight text or structured execution contrasts."""
    return (
        _pair(
            ("right triangle area in whole units", lambda a, b: a * b // 2),
            ("integer hypotenuse", lambda a, b: math.isqrt(a * a + b * b)),
            (8, 15),
            (12, 35),
            (9, 40),
        ),
        _pair(
            ("kilometers per hour to meters per second", lambda v: v * 5 / 18),
            ("meters per second to kilometers per hour", lambda v: v * 18 / 5),
            (45,),
            (81,),
            (135,),
        ),
        _pair(
            ("polygon interior angle sum in degrees", lambda n: (n - 2) * 180),
            ("polygon diagonal count", lambda n: n * (n - 3) // 2),
            (19,),
            (14,),
            (17,),
        ),
        _pair(
            (
                "compound growth in whole units",
                lambda n, p, t: n * (100 + p) ** t // 100**t,
            ),
            ("simple growth in whole units", lambda n, p, t: n * (100 + p * t) // 100),
            (1000, 10, 3),
            (400, 25, 2),
            (900, 20, 2),
        ),
        _pair(
            ("elementwise absolute values", lambda xs: [abs(x) for x in xs]),
            ("elementwise squares", lambda xs: [x * x for x in xs]),
            ([-3, 2, -5],),
            ([1, -4, -6],),
            ([-8, 2, 3],),
        ),
        _pair(
            ("sum of positive divisors", lambda n: sum(_divisors(n))),
            ("number of positive divisors", lambda n: len(_divisors(n))),
            (28,),
            (36,),
            (64,),
        ),
        _pair(
            (
                "singleton values",
                lambda xs: sorted(k for k, n in Counter(xs).items() if n == 1),
            ),
            (
                "repeated values",
                lambda xs: sorted(k for k, n in Counter(xs).items() if n > 1),
            ),
            ([3, 2, 3, 1, 2],),
            ([4, 7, 5, 7],),
            ([8, 8, 9, 6, 6, 9, 0],),
        ),
        _pair(
            ("seconds to hours minutes seconds", lambda n: _duration(n, 60)),
            ("minutes to days hours minutes", lambda n: _duration(n, 24)),
            (3672,),
            (7505,),
            (90061,),
        ),
        _pair(
            ("regular English plural", _plural),
            ("singular possessive", lambda noun: noun + "'s"),
            ("fox",),
            ("berry",),
            ("cup",),
        ),
        _pair(
            (
                "double each digit numerically",
                lambda s: re.sub("[0-9]", lambda m: str(2 * int(m[0])), s),
            ),
            (
                "duplicate capital letters",
                lambda s: re.sub("[A-Z]", lambda m: m[0] * 2, s),
            ),
            ("B4-p9",),
            ("V2Xq",),
            ("6aR3",),
        ),
        _pair(
            ("expand tabs at four columns", lambda s: s.expandtabs(4)),
            ("normalize whitespace runs", lambda s: " ".join(s.split())),
            ("map\t  pin",),
            ("ice\t boat",),
            ("ox\tdew",),
        ),
        _pair(
            (
                "weekday name from calendar date",
                lambda s: _WEEKDAYS[date.fromisoformat(s).weekday()],
            ),
            (
                "month name from calendar date",
                lambda s: _MONTHS[date.fromisoformat(s).month - 1],
            ),
            ("2024-01-01",),
            ("2024-02-29",),
            ("2000-04-01",),
        ),
        _pair(
            ("compact quantity label", lambda word, n: f"{n} x {word}"),
            ("repeat quantity as comma list", lambda word, n: ",".join([word] * n)),
            ("fig", 3),
            ("yam", 2),
            ("nut", 4),
        ),
        _pair(
            ("compact 24 hour clock", lambda s: s.replace(":", "")),
            ("12 hour clock with period", _civil),
            ("14:35",),
            ("00:40",),
            ("09:08",),
        ),
        _pair(
            ("retain string values", lambda xs: [x for x in xs if isinstance(x, str)]),
            ("retain integer values", lambda xs: [x for x in xs if isinstance(x, int)]),
            ([1, "d", 9],),
            (["b", 5, "u"],),
            ([8, "w", "p", 4],),
        ),
        _pair(
            ("display in cents", lambda cents: f"{cents} cents"),
            ("display in dollars", lambda cents: f"${cents // 100}.{cents % 100:02d}"),
            (341,),
            (2050,),
            (908,),
        ),
    )
