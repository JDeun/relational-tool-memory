"""R7771. New practical calculation and formatting tasks for the held-out panel."""

from calendar import monthrange
from datetime import date, timedelta


def _qty(s):
    return int(s.split()[0])


def _ceil(n, d):
    return (n + d - 1) // d


def _survey():
    return (
        (
            "en square metres of a surveyed parcel with versus without a rectangular easement",
            (lambda a, b, w, h: a * b, lambda a, b, w, h: a * b - w * h),
            (210, 165, 35, 28),
            (320, 120, 52, 40),
            (188, 250, 30, 48),
            (285, 195, 42, 25),
        ),
        (
            "en field area in square metres from map millimetres outlined at survey scales one to 2000 versus 2500",
            (lambda x, y: x * y * 4, lambda x, y: x * y * 25 // 4),
            (112, 75),
            (84, 92),
            (140, 65),
            (102, 120),
        ),
        (
            "en drone strip coverage in square metres accounting for overlap in one versus both directions",
            (
                lambda n, a, b, x, y: n * (a - x) * b,
                lambda n, a, b, x, y: n * (a - x) * (b - y),
            ),
            (20, 55, 40, 5, 8),
            (15, 80, 45, 8, 5),
            (22, 48, 50, 6, 10),
            (18, 65, 48, 10, 6),
        ),
        (
            "en surveyed contour length in millimetres using grid axes versus diagonal shortcuts",
            (
                lambda steps, corner: 1000 * steps,
                lambda steps, corner: 1000 * (steps - 2 * corner) + 1414 * corner,
            ),
            (64, 11),
            (51, 16),
            (78, 20),
            (43, 7),
        ),
    )


def _settlement():
    return (
        (
            "en marketplace settlement after platform fee versus seller balance after returns",
            (
                lambda gross, pct, returns: gross * (100 - pct) // 100,
                lambda gross, pct, returns: (gross - returns) * (100 - pct) // 100,
            ),
            (54000, 12, 2500),
            (68000, 15, 4200),
            (72500, 8, 5500),
            (43600, 10, 1600),
        ),
        (
            "en training budget with matching funds capped by employer versus uncapped",
            (
                lambda grant, rate, cap: grant + min(cap, grant * rate // 100),
                lambda grant, rate, cap: grant + grant * rate // 100,
            ),
            (32000, 50, 9500),
            (24500, 80, 14500),
            (56000, 25, 7800),
            (41300, 60, 12000),
        ),
        (
            "en annual licence bundle charged per named seat versus peak concurrent seat",
            (
                lambda seats, peak, base, price: base + seats * price,
                lambda seats, peak, base, price: base + peak * price,
            ),
            (145, 83, 6500, 220),
            (260, 112, 8700, 175),
            (172, 96, 5800, 315),
            (194, 152, 7400, 240),
        ),
        (
            "en cash invoice total rounding each line down to ten cents versus rounding the final amount",
            (
                lambda n, unit: n * (unit // 10) * 10,
                lambda n, unit: (n * unit // 10) * 10,
            ),
            (185, 273),
            (112, 459),
            (235, 178),
            (94, 627),
        ),
    )


def _electricity():
    return (
        (
            "en battery energy in milliwatt hours at nominal versus full charge voltage",
            (lambda s: _qty(s) * 37 // 10, lambda s: _qty(s) * 42 // 10),
            ("7200 mAh",),
            ("11500 mAh",),
            ("8600 mAh",),
            ("5600 mAh",),
        ),
        (
            "en machine energy in watt hours under continuous running versus standby during breaks",
            (
                lambda w, h, stop, idle: w * h,
                lambda w, h, stop, idle: w * (h - stop) + idle * stop,
            ),
            (1850, 14, 3, 70),
            (3200, 12, 2, 120),
            (4750, 10, 4, 85),
            (2150, 18, 5, 130),
        ),
        (
            "en utility bill in cents under block pricing versus final block price for all usage",
            (
                lambda n, limit, base, extra: base * limit + (n - limit) * extra,
                lambda n, limit, base, extra: n * extra,
            ),
            (1360, 500, 12, 19),
            (1850, 650, 14, 24),
            (2450, 750, 11, 18),
            (1925, 800, 16, 22),
        ),
        (
            "en generator output in watts with compounded versus additive percentage losses",
            (
                lambda n, a, b: n * (100 - a) * (100 - b) // 10000,
                lambda n, a, b: n * (100 - a - b) // 100,
            ),
            (48000, 10, 15),
            (52500, 8, 20),
            (72000, 12, 5),
            (33500, 20, 10),
        ),
    )


def _software():
    return (
        (
            "en upload transfer bytes using decimal kilobytes versus binary kibibytes",
            (lambda n: 1000 * _qty(n), lambda n: 1024 * _qty(n)),
            ("46 units",),
            ("73 units",),
            ("58 units",),
            ("29 units",),
        ),
        (
            "en staging table rows from product of stores and days with all products versus active products",
            (
                lambda stores, days, n, hidden: stores * days * n,
                lambda stores, days, n, hidden: stores * days * (n - hidden),
            ),
            (24, 28, 56, 8),
            (38, 14, 85, 15),
            (16, 31, 92, 12),
            (32, 21, 65, 6),
        ),
        (
            "en stored text bytes before versus after replacing three byte symbols with six byte escapes",
            (lambda chars, n: chars + 2 * n, lambda chars, n: chars + 5 * n),
            (18500, 735),
            (31200, 1620),
            (22900, 930),
            (44000, 2510),
        ),
        (
            "en scheduled monitoring polls per week with or without the weekend",
            (
                lambda n, mins: n * 7 * 1440 // mins,
                lambda n, mins: n * 5 * 1440 // mins,
            ),
            (63, 15),
            (92, 20),
            (55, 12),
            (136, 30),
        ),
    )


def _inventory():
    return (
        (
            "en lot label total pieces versus intact cartons plus loose pieces",
            (
                lambda total, size: f"{total:05}pcs",
                lambda total, size: f"{total // size:03}x+{total % size:03}",
            ),
            (1824, 25),
            (937, 16),
            (2569, 48),
            (4173, 84),
        ),
        (
            "en crates in stock after delivery versus demand shortfall after fulfilling open orders",
            (
                lambda onhand, coming, orders: f"{onhand + coming:04}ct",
                lambda onhand, coming, orders: f"{orders - onhand - coming:04}ct",
            ),
            (482, 157, 880),
            (765, 112, 1042),
            (344, 230, 997),
            (638, 321, 1406),
        ),
        (
            "en retail shelf capacity filled lengthwise versus crosswise",
            (
                lambda a, b, w, d: f"{(a // w) * (b // d):04}pc",
                lambda a, b, w, d: f"{(a // d) * (b // w):04}pc",
            ),
            (189, 92, 17, 12),
            (244, 135, 22, 14),
            (207, 116, 18, 13),
            (278, 154, 21, 16),
        ),
        (
            "en stock label replenishment trigger versus maximum after one supplier delivery",
            (
                lambda daily, delay, buffer, lot: f"{daily * delay + buffer:04}ea",
                lambda daily, delay, buffer, lot: (
                    f"{daily * delay + buffer + lot:04}ea"
                ),
            ),
            (42, 12, 65, 320),
            (85, 5, 115, 410),
            (57, 9, 82, 260),
            (68, 8, 140, 520),
        ),
    )


def _dates():
    return (
        (
            "en month end cut off versus first business day of the following month",
            (lambda y, m: date(y, m, monthrange(y, m)[1]).isoformat(), _business_day),
            (2027, 7),
            (2032, 12),
            (2036, 2),
            (2028, 9),
        ),
        (
            "en project checkpoint at seven day intervals counting kickoff as week zero versus one",
            (
                lambda s, n: (date.fromisoformat(s) + timedelta(weeks=n)).isoformat(),
                lambda s, n: (
                    date.fromisoformat(s) + timedelta(weeks=n - 1)
                ).isoformat(),
            ),
            ("2031-01-13", 4),
            ("2028-02-08", 5),
            ("2032-11-21", 8),
            ("2025-06-07", 3),
        ),
        (
            "en accounting date exported in month day year versus day month year order",
            (
                lambda s: date.fromisoformat(s).strftime("%m/%d/%Y"),
                lambda s: date.fromisoformat(s).strftime("%d/%m/%Y"),
            ),
            ("2027-08-19",),
            ("2034-02-23",),
            ("2030-05-12",),
            ("2025-09-04",),
        ),
        (
            "en calendar ID by numbered day of year versus week and weekday",
            (lambda s: date.fromisoformat(s).strftime("%Y-%j"), _week_id),
            ("2026-02-10",),
            ("2030-07-09",),
            ("2028-04-01",),
            ("2032-03-15",),
        ),
    )


def _business_day(y, m):
    current = date(y, m, monthrange(y, m)[1]) + timedelta(days=1)
    while current.weekday() >= 5:
        current += timedelta(days=1)
    return current.isoformat()


def _week_id(s):
    y, w, d = date.fromisoformat(s).isocalendar()
    return f"{y}W{w:02}{d}"


def _work_logs():
    return (
        (
            "en call handling bill in minutes per started minute versus started five minute block",
            (
                lambda s: f"{_ceil(_qty(s), 60):03}min",
                lambda s: f"{5 * _ceil(_qty(s), 300):03}min",
            ),
            ("782 sec",),
            ("2240 sec",),
            ("3197 sec",),
            ("1079 sec",),
        ),
        (
            "en studio hire duration in hours and minutes with setup included versus excluded",
            (
                lambda start, end, setup: _clock(end - start + setup),
                lambda start, end, setup: _clock(end - start),
            ),
            (515, 955, 35),
            (620, 1090, 20),
            (465, 855, 45),
            (550, 915, 55),
        ),
        (
            "en timesheet billing minutes to nearest tenth versus nearest quarter hour",
            (
                lambda s: f"{6 * ((_qty(s) + 3) // 6):04}m",
                lambda s: f"{15 * ((_qty(s) + 7) // 15):04}m",
            ),
            ("407 mins",),
            ("566 mins",),
            ("757 mins",),
            ("518 mins",),
        ),
        (
            "en dashboard elapsed timer in hours and minutes versus days and hours",
            (
                lambda s: _clock(_qty(s)),
                lambda s: f"{_qty(s) // 1440:02}d{_qty(s) % 1440 // 60:02}h",
            ),
            ("3572 min",),
            ("2495 min",),
            ("5155 min",),
            ("1928 min",),
        ),
    )


def _clock(n):
    return f"{n // 60:02}h{n % 60:02}m"


def _mm(tenths):
    return f"{tenths // 10:04}.{tenths % 10}mm"


def _conversions():
    return (
        (
            "en orchard surface in square metres versus square yards rounded down to whole units",
            (
                lambda s: f"{_qty(s) * 100:06}m2",
                lambda s: f"{_qty(s) * 100 * 10000**2 // 9144**2:05}yd2",
            ),
            ("235 ares",),
            ("410 ares",),
            ("128 ares",),
            ("364 ares",),
        ),
        (
            "en espresso recipe label brew ratio of two versus three from ground coffee mass",
            (lambda s: f"{2 * _qty(s):03} g", lambda s: f"{3 * _qty(s):03} g"),
            ("17 grams",),
            ("23 grams",),
            ("19 grams",),
            ("26 grams",),
        ),
        (
            "en workshop measurement tenths of millimetres for inches versus centimetres",
            (lambda s: _mm(254 * _qty(s)), lambda s: _mm(100 * _qty(s))),
            ("36 ticks",),
            ("53 ticks",),
            ("92 ticks",),
            ("74 ticks",),
        ),
        (
            "en fuel storage label in 20 litre cans rounded up for capacity versus complete cans dispensed",
            (
                lambda s: f"{_ceil(_qty(s), 20):03}can",
                lambda s: f"{_qty(s) // 20:03}can",
            ),
            ("764 L",),
            ("1126 L",),
            ("591 L",),
            ("943 L",),
        ),
    )


def factory() -> tuple:
    return (
        _survey()
        + _settlement()
        + _electricity()
        + _software()
        + _inventory()
        + _dates()
        + _work_logs()
        + _conversions()
    )
