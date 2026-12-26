"""R7671. Eight numerical families for independent joint-tool evaluation."""

from datetime import date, timedelta
from math import isqrt


def _orders():
    return (
        (
            "twenty percent off before versus after store credit",
            (lambda n, c: n * 4 // 5 - c, lambda n, c: (n - c) * 4 // 5),
            (760, 85),
            (445, 70),
            (980, 130),
            (625, 95),
        ),
        (
            "regular versus final instalment with remainder due last",
            (lambda n, m: n // m, lambda n, m: n // m + n % m),
            (1257, 11),
            (2388, 7),
            (1995, 8),
            (3911, 12),
        ),
        (
            "available balance after holds versus projected balance after receipts",
            (
                lambda balance, holds, receipts: balance - holds,
                lambda balance, holds, receipts: balance + receipts,
            ),
            (640, 138, 73),
            (350, 57, 91),
            (818, 207, 41),
            (542, 29, 156),
        ),
        (
            "extra units to reach revenue target versus units already sold",
            (
                lambda goal, sales, p: (goal - sales + p - 1) // p,
                lambda goal, sales, p: sales // p,
            ),
            (960, 540, 12),
            (825, 465, 15),
            (980, 392, 14),
            (765, 324, 9),
        ),
    )


def _freight():
    return (
        (
            "dimensional weight with parcel divisors 5000 versus 6000",
            (
                lambda a, b, c: (a * b * c + 4999) // 5000,
                lambda a, b, c: (a * b * c + 5999) // 6000,
            ),
            (60, 50, 40),
            (65, 40, 35),
            (80, 40, 50),
            (72, 55, 45),
        ),
        (
            "sellable stock when damage counts pieces versus cartons",
            (lambda n, k, d: n * k - d, lambda n, k, d: (n - d) * k),
            (18, 24, 3),
            (27, 16, 4),
            (13, 42, 2),
            (35, 18, 5),
        ),
        (
            "cartons per layer on a 120 by 100 pallet in two orientations",
            (
                lambda w, h: (120 // w) * (100 // h),
                lambda w, h: (120 // h) * (100 // w),
            ),
            (17, 22),
            (26, 12),
            (19, 29),
            (11, 18),
        ),
        (
            "whole days of supply at current versus forecast demand",
            (
                lambda stock, now, future: stock // now,
                lambda stock, now, future: stock // future,
            ),
            (530, 16, 13),
            (720, 15, 25),
            (941, 22, 20),
            (481, 21, 15),
        ),
    )


def _delivery(s, n, weekdays):
    d = date.fromisoformat(s)
    while n > 0:
        d += timedelta(days=1)
        if not weekdays or d.weekday() < 5:
            n -= 1
    return d.isoformat()


def _concert(clock, duration, sets, cleanup):
    h, m = map(int, clock.split(":"))
    hours, minutes = divmod(
        60 * h + m + sets * duration + 15 * (sets - 1 + cleanup), 60
    )
    return f"{hours % 24:02}:{minutes:02}"


def _schedules():
    return (
        (
            "parallel versus serial preparations followed by setup",
            (lambda a, b, s: max(a, b) + s, lambda a, b, s: a + b + s),
            (86, 57, 22),
            (71, 103, 36),
            (124, 101, 12),
            (79, 96, 25),
        ),
        (
            "parking charge by started hour with versus without grace minutes",
            (
                lambda m, r, g: ((max(m - g, 0) + 59) // 60) * r,
                lambda m, r, g: ((m + 59) // 60) * r,
            ),
            (143, 18, 30),
            (215, 15, 45),
            (133, 21, 20),
            (121, 25, 35),
        ),
        (
            "delivery date counting calendar days versus Monday through Friday",
            (lambda s, n: _delivery(s, n, False), lambda s, n: _delivery(s, n, True)),
            ("2026-01-08", 5),
            ("2026-03-27", 3),
            ("2026-04-20", 9),
            ("2026-02-18", 12),
        ),
        (
            "concert finish versus venue clear time with fifteen minute breaks",
            (
                lambda t, d, n: _concert(t, d, n, 0),
                lambda t, d, n: _concert(t, d, n, 1),
            ),
            ("14:15", 45, 3),
            ("18:20", 32, 4),
            ("07:35", 50, 2),
            ("23:10", 25, 3),
        ),
    )


def _devices():
    return (
        (
            "oscillator period versus half period in whole microseconds",
            (lambda hz: 1000000 // hz, lambda hz: 500000 // hz),
            (2000,),
            (3200,),
            (1250,),
            (1500,),
        ),
        (
            "mono sample bytes for sixteen versus twenty four bit audio",
            (lambda n: 2 * n, lambda n: 3 * n),
            (287,),
            (163,),
            (309,),
            (207,),
        ),
        (
            "allocated blocks for four versus eight kibibyte pages",
            (lambda k: (k + 3) // 4, lambda k: (k + 7) // 8),
            (237,),
            (113,),
            (302,),
            (189,),
        ),
        (
            "payload bytes for standard IPv4 TCP versus UDP without options",
            (lambda mtu: int(mtu[:-1]) - 40, lambda mtu: int(mtu[:-1]) - 28),
            ("1500B",),
            ("1420B",),
            ("9000B",),
            ("1280B",),
        ),
    )


def _facilities():
    return (
        (
            "centred art horizontal versus vertical mat width",
            (lambda w, h, a, b: (w - a) // 2, lambda w, h, a, b: (h - b) // 2),
            (92, 73, 46, 39),
            (81, 95, 53, 41),
            (130, 84, 66, 46),
            (104, 117, 54, 43),
        ),
        (
            "pool litres with sloping bottom versus constant deep end",
            (lambda w, l, a, b: 5 * w * l * (a + b), lambda w, l, a, b: 10 * w * l * b),
            (8, 4, 90, 150),
            (6, 5, 100, 180),
            (9, 3, 100, 140),
            (7, 6, 80, 130),
        ),
        (
            "outer row versus interior pavers on a rectangular patio",
            (lambda w, h: 2 * (w + h) - 4, lambda w, h: (w - 2) * (h - 2)),
            (10, 11),
            (9, 14),
            (7, 15),
            (11, 6),
        ),
        (
            "roof horizontal projection versus sloping sheet area",
            (
                lambda run, rise, w: run * w,
                lambda run, rise, w: isqrt(run**2 + rise**2) * w,
            ),
            (12, 5, 18),
            (15, 8, 21),
            (24, 7, 14),
            (20, 21, 13),
        ),
    )


def _metrics():
    return (
        (
            "weighted grade doubling first versus second examination",
            (lambda a, b: (2 * a + b) // 3, lambda a, b: (a + 2 * b) // 3),
            (87, 66),
            (72, 93),
            (96, 78),
            (63, 81),
        ),
        (
            "weekly range versus absolute opening to closing move",
            (lambda x: max(x) - min(x), lambda x: abs(x[-1] - x[0])),
            ([42, 15, 69, 24],),
            ([36, 92, 74, 81],),
            ([85, 28, 64, 47],),
            ([72, 87, 20, 51],),
        ),
        (
            "walking metres at measured versus default step length",
            (lambda n, a, b: n * a // 100, lambda n, a, b: n * b // 100),
            (1150, 72, 85),
            (875, 64, 77),
            (962, 80, 69),
            (1230, 65, 75),
        ),
        (
            "sales as percent of last year versus percent of plan",
            (lambda a, b, c: 100 * a // b, lambda a, b, c: 100 * a // c),
            (135, 180, 225),
            (158, 200, 180),
            (198, 240, 300),
            (144, 150, 180),
        ),
    )


def _pairs():
    return (
        (
            "tank free litres versus percent filled for two tanks",
            (
                lambda c, x: tuple(a - b for a, b in zip(c, x, strict=True)),
                lambda c, x: tuple(100 * b // a for a, b in zip(c, x, strict=True)),
            ),
            ((123, 145), (78, 95)),
            ((145, 115), (57, 67)),
            ((130, 165), (92, 120)),
            ((111, 152), (88, 62)),
        ),
        (
            "preview dimensions at half versus two thirds of full size",
            (lambda w, h: (w // 2, h // 2), lambda w, h: (2 * w // 3, 2 * h // 3)),
            (612, 432),
            (744, 528),
            (960, 720),
            (426, 588),
        ),
        (
            "daily low and high versus means of morning and afternoon",
            (lambda x: (min(x), max(x)), lambda x: (sum(x[:2]) // 2, sum(x[2:]) // 2)),
            ([22, 28, 36, 27],),
            ([17, 15, 23, 19],),
            ([31, 37, 29, 25],),
            ([13, 21, 33, 17],),
        ),
        (
            "two store two day sales totals by store versus by day",
            (lambda a, b, c, d: (a + c, b + d), lambda a, b, c, d: (a + b, c + d)),
            (24, 17, 32, 21),
            (39, 14, 25, 19),
            (17, 13, 44, 35),
            (32, 46, 15, 23),
        ),
    )


def _pace(seconds):
    m, s = divmod(seconds, 60)
    return f"{m:02}:{s:02}"


def _quote(n):
    return f"${n // 100}.{n % 100:02}"


def _labels():
    return (
        (
            "debit in cents with leading versus trailing minus sign",
            (
                lambda n: f"-{n // 100}.{n % 100:02}",
                lambda n: f"{n // 100}.{n % 100:02}-",
            ),
            (1385,),
            (7046,),
            (5290,),
            (2819,),
        ),
        (
            "lens label with aperture versus focal length first",
            (
                lambda f, a: f"f/{a // 10}.{a % 10} {f}mm",
                lambda f, a: f"{f}mm f/{a // 10}.{a % 10}",
            ),
            (50, 28),
            (85, 18),
            (24, 40),
            (35, 14),
        ),
        (
            "400 metre lap converted to pace per kilometre versus 800 metres",
            (lambda n: _pace(5 * n // 2), lambda n: _pace(2 * n)),
            (84,),
            (106,),
            (74,),
            (138,),
        ),
        (
            "bid versus ask label from midpoint and half spread in cents",
            (lambda n, d: _quote(n - d), lambda n, d: _quote(n + d)),
            (4605, 27),
            (7920, 35),
            (1823, 14),
            (6950, 75),
        ),
    )


def factory() -> tuple:
    """Each task holds two callables and four independent inputs."""
    return (
        _orders()
        + _freight()
        + _schedules()
        + _devices()
        + _facilities()
        + _metrics()
        + _pairs()
        + _labels()
    )
