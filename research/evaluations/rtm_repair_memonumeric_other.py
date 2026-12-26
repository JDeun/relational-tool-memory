"""R7656. Independent calculations across eight families of practical tools."""

from datetime import date, timedelta
from math import isqrt


def _orders():
    return (
        (
            "rebate per unit versus per order",
            (lambda n, p, r: n * (p - r), lambda n, p, r: n * p - r),
            (5, 84, 9),
            (7, 96, 11),
            (3, 77, 14),
            (6, 68, 8),
        ),
        (
            "gross profit versus cost of items sold",
            (lambda n, p, c: n * (p - c), lambda n, p, c: n * c),
            (8, 73, 41),
            (5, 94, 37),
            (9, 83, 44),
            (6, 102, 45),
        ),
        (
            "plan with included visits versus pay per visit",
            (lambda n, p, q, f: f + max(n - q, 0) * p, lambda n, p, q, f: n * p),
            (30, 9, 14, 121),
            (23, 8, 18, 152),
            (42, 7, 22, 190),
            (35, 6, 17, 125),
        ),
        (
            "points per ten spent by month versus by invoice",
            (
                lambda *bills: sum(bills) // 10,
                lambda *bills: sum(x // 10 for x in bills),
            ),
            (227, 184, 95),
            (142, 255, 268),
            (173, 126, 165),
            (309, 213, 192),
        ),
    )


def _minutes(t):
    h, m = map(int, t.split(":"))
    return 60 * h + m


def _travel():
    return (
        (
            "hourly speed versus mean leg speed on 15 and 45 minute legs",
            (lambda a, b: a + b, lambda a, b: (6 * a + 2 * b) // 3),
            (17, 42),
            (9, 54),
            (22, 48),
            (13, 51),
        ),
        (
            "fuel range to empty versus to reserve",
            (
                lambda volume, rate, reserve: volume * rate,
                lambda volume, rate, reserve: (volume - reserve) * rate,
            ),
            (42, 13, 5),
            (31, 16, 4),
            (53, 11, 7),
            (28, 14, 3),
        ),
        (
            "trip minutes including versus excluding breaks",
            (
                lambda a, b, pause: (_minutes(b) - _minutes(a)) % 1440,
                lambda a, b, pause: (_minutes(b) - _minutes(a)) % 1440 - pause,
            ),
            ("08:45", "12:20", 25),
            ("15:32", "18:57", 10),
            ("21:48", "01:59", 27),
            ("07:20", "10:05", 15),
        ),
        (
            "compass heading to true versus true to compass with east positive",
            (lambda h, d: f"{(h + d) % 360:03}", lambda h, d: f"{(h - d) % 360:03}"),
            (344, 27),
            (129, -8),
            (235, 16),
            (7, -19),
        ),
    )


def _materials():
    return (
        (
            "cable across a rectangle versus along its edges",
            (lambda p: isqrt(p[0] ** 2 + p[1] ** 2), lambda p: sum(p)),
            ((21, 28),),
            ((36, 15),),
            ((40, 30),),
            ((33, 56),),
        ),
        (
            "frame with vertical versus horizontal dividers",
            (lambda w, h, n: 2 * (w + h) + n * h, lambda w, h, n: 2 * (w + h) + n * w),
            (84, 57, 2),
            (49, 75, 3),
            (96, 51, 1),
            (64, 82, 2),
        ),
        (
            "first versus second pigment volume in a blend",
            (lambda v, a, b: v * a // (a + b), lambda v, a, b: v * b // (a + b)),
            (840, 5, 2),
            (630, 2, 5),
            (968, 3, 5),
            (744, 5, 3),
        ),
        (
            "minimum fence posts on a loop versus an open run",
            (lambda n, g: (n + g - 1) // g, lambda n, g: (n + g - 1) // g + 1),
            (178, 4),
            (102, 5),
            (245, 7),
            (143, 6),
        ),
    )


def _next_month(s):
    d = date.fromisoformat(s)
    return (d.replace(day=28) + timedelta(days=4)).replace(day=1)


def _day(s, weekday):
    d = date.fromisoformat(s)
    return (d + timedelta(days=weekday - d.weekday())).isoformat()


def _frames(n, fps):
    seconds, f = divmod(n, fps)
    m, s = divmod(seconds, 60)
    return f"{m:02}:{s:02}:{f:02}"


def _timekeeping():
    return (
        (
            "paid minutes at time and a half versus double overtime",
            (
                lambda regular, extra: regular + 3 * extra // 2,
                lambda regular, extra: regular + 2 * extra,
            ),
            (460, 58),
            (430, 32),
            (320, 44),
            (380, 90),
        ),
        (
            "last billing day versus next statement day",
            (
                lambda d: (_next_month(d) - timedelta(days=1)).isoformat(),
                lambda d: _next_month(d).isoformat(),
            ),
            ("2025-02-13",),
            ("2024-02-20",),
            ("2023-12-08",),
            ("2026-09-04",),
        ),
        (
            "Monday versus Friday of the given ISO week",
            (lambda d: _day(d, 0), lambda d: _day(d, 4)),
            ("2026-01-07",),
            ("2026-04-02",),
            ("2026-03-15",),
            ("2026-02-17",),
        ),
        (
            "film frame timecode at 24 versus 30 fps",
            (lambda n: _frames(n, 24), lambda n: _frames(n, 30)),
            (1803,),
            (3677,),
            (992,),
            (2569,),
        ),
    )


def _units():
    return (
        (
            "picas in typographic points versus CSS pixels",
            (lambda s: int(s[:-2]) * 12, lambda s: int(s[:-2]) * 16),
            ("27pc",),
            ("41pc",),
            ("19pc",),
            ("34pc",),
        ),
        (
            "audio samples per channel at 44100 versus 48000 Hz",
            (lambda s: int(s[:-2]) * 441 // 10, lambda s: int(s[:-2]) * 48),
            ("90ms",),
            ("170ms",),
            ("60ms",),
            ("120ms",),
        ),
        (
            "recipe volume with 240 versus 250 millilitre cups",
            (lambda cups, ml: cups * 240 + ml, lambda cups, ml: cups * 250 + ml),
            (8, 35),
            (13, 80),
            (6, 120),
            (10, 55),
        ),
        (
            "ground distance on 1 to 25000 versus 1 to 50000 maps",
            (lambda s: f"{int(s[:-2]) * 25}m", lambda s: f"{int(s[:-2]) * 50}m"),
            ("13mm",),
            ("9mm",),
            ("17mm",),
            ("11mm",),
        ),
    )


def _statistics():
    return (
        (
            "jury total excluding lowest versus highest mark",
            (lambda x: sum(x) - min(x), lambda x: sum(x) - max(x)),
            ([62, 81, 77, 56],),
            ([88, 68, 55, 73],),
            ([45, 77, 51, 83],),
            ([91, 87, 82, 76],),
        ),
        (
            "signal peak to peak versus twice maximum magnitude",
            (lambda *s: max(s) - min(s), lambda *s: 2 * max(map(abs, s))),
            (-18, 42, -29),
            (-31, 24, 12),
            (29, -14, 22),
            (19, -47, 17),
        ),
        (
            "allowance after peak usage versus cumulative usage",
            (lambda n, x: n - max(x), lambda n, x: n - sum(x)),
            (610, [44, 88, 51]),
            (780, [90, 54, 28]),
            (510, [96, 37, 44]),
            (695, [41, 62, 73]),
        ),
        (
            "whole unit mean absolute versus root mean square error",
            (
                lambda *e: sum(map(abs, e)) // len(e),
                lambda *e: isqrt(sum(v * v for v in e) // len(e)),
            ),
            (12, 24, 36),
            (35, -17, 8),
            (-28, 44, -25),
            (14, 39, 25),
        ),
    )


def _pairs():
    return (
        (
            "net versus gross weights from two scale readings",
            (
                lambda x, t: tuple(v - t for v in x),
                lambda x, t: tuple(v + t for v in x),
            ),
            ((41, 53), 4),
            ((75, 34), 8),
            ((62, 88), 5),
            ((28, 71), 7),
        ),
        (
            "basketball halftime versus final score from two halves",
            (lambda a, b: a, lambda a, b: (a[0] + b[0], a[1] + b[1])),
            ((42, 53), (31, 28)),
            ((37, 41), (40, 39)),
            ((51, 38), (34, 28)),
            ((34, 36), (37, 29)),
        ),
        (
            "means of disjoint pairs versus overlapping triples",
            (
                lambda x: ((x[0] + x[1]) // 2, (x[2] + x[3]) // 2),
                lambda x: (sum(x[:3]) // 3, sum(x[1:]) // 3),
            ),
            ([22, 48, 39, 73],),
            ([61, 57, 24, 36],),
            ([80, 52, 48, 26],),
            ([41, 25, 70, 52],),
        ),
        (
            "regular and reserved seats with one row versus one column reserved",
            (lambda r, c: ((r - 1) * c, c), lambda r, c: ((c - 1) * r, r)),
            (17, 23),
            (31, 19),
            (12, 21),
            (27, 16),
        ),
    )


def _longitude(minutes, positive):
    deg, m = divmod(abs(minutes), 60)
    hemi = positive if minutes > 0 else ("W" if positive == "E" else "E")
    return f"{deg:03}d{m:02}{hemi}"


def _labels():
    return (
        (
            "euro cents as prefixed point versus suffixed comma price",
            (
                lambda n: f"EUR {n // 100}.{n % 100:02}",
                lambda n: f"{n // 100},{n % 100:02} EUR",
            ),
            (5460,),
            (9135,),
            (1278,),
            (7432,),
        ),
        (
            "longitude label in east positive versus west positive convention",
            (lambda n: _longitude(n, "E"), lambda n: _longitude(n, "W")),
            (7462,),
            (-2309,),
            (-8537,),
            (3215,),
        ),
        (
            "race bib field padded with zeroes versus dashes",
            (lambda n: f"{n:05d}", lambda n: f"{n:->5d}"),
            (748,),
            (91,),
            (6205,),
            (386,),
        ),
        (
            "RGB web colour uppercase versus lowercase",
            (
                lambda r, g, b: f"#{r:02X}{g:02X}{b:02X}",
                lambda r, g, b: f"#{r:02x}{g:02x}{b:02x}",
            ),
            (180, 45, 235),
            (31, 209, 96),
            (254, 155, 23),
            (77, 34, 170),
        ),
    )


def factory() -> tuple:
    """Eight ordered groups of four comparisons, with no eager calls."""
    return (
        _orders()
        + _travel()
        + _materials()
        + _timekeeping()
        + _units()
        + _statistics()
        + _pairs()
        + _labels()
    )
