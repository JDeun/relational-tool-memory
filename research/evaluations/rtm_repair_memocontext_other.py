"""R7737. Paired numerical tools with compact records, units and formatted labels."""

from datetime import date, timedelta


def _amount(s):
    return int(s.partition(" ")[0])


def _ceil(n, d):
    return (n + d - 1) // d


def _transit():
    return (
        (
            "rail trip decimetres per second versus kilometres per hour",
            (
                lambda r: 10000 * r["km"] // (60 * r["min"]),
                lambda r: 60 * r["km"] // r["min"],
            ),
            ({"km": 36, "min": 18},),
            ({"km": 72, "min": 32},),
            ({"km": 91, "min": 35},),
            ({"km": 66, "min": 22},),
        ),
        (
            "seat kilometres offered versus occupied on a shuttle",
            (
                lambda km, seats, riders: km * seats,
                lambda km, seats, riders: km * riders,
            ),
            (16, 48, 31),
            (19, 36, 24),
            (13, 52, 41),
            (21, 41, 27),
        ),
        (
            "minutes over two downstream legs versus two upstream legs of equal length",
            (
                lambda km, v, f: 120 * km // (v + f),
                lambda km, v, f: 120 * km // (v - f),
            ),
            (25, 18, 2),
            (42, 24, 4),
            (38, 25, 5),
            (33, 17, 3),
        ),
        (
            "minutes until opposing trains meet versus one overtakes the other",
            (
                lambda gap, a, b: 60 * gap // (a + b),
                lambda gap, a, b: 60 * gap // (a - b),
            ),
            (62, 95, 35),
            (90, 120, 45),
            (59, 86, 30),
            (84, 112, 48),
        ),
    )


def _press():
    return (
        (
            "book spine thickness in tenths of millimetres for single versus double sided pages",
            (
                lambda pages, um: pages * um // 100,
                lambda pages, um: _ceil(pages, 2) * um // 100,
            ),
            (480, 90),
            (390, 80),
            (312, 125),
            (525, 110),
        ),
        (
            "printable label area versus rectangular bleed area outside trim",
            (
                lambda w, h, b: (w - 2 * b) * (h - 2 * b),
                lambda w, h, b: (w + 2 * b) * (h + 2 * b) - w * h,
            ),
            (36, 24, 3),
            (42, 29, 4),
            (32, 31, 5),
            (46, 22, 2),
        ),
        (
            "sign width in pixels at 96 versus 144 pixels per inch",
            (lambda s: 96 * _amount(s), lambda s: 144 * _amount(s)),
            ("23 in",),
            ("42 in",),
            ("19 in",),
            ("35 in",),
        ),
        (
            "ink impressions on covers versus inner spreads of a booklet run",
            (
                lambda n, p, colors: n * 2 * colors,
                lambda n, p, colors: n * (p - 4) // 2,
            ),
            (73, 20, 3),
            (47, 24, 4),
            (69, 28, 2),
            (52, 16, 4),
        ),
    )


def _service():
    return (
        (
            "service desk missed commitments versus requests still within deadline",
            (lambda d: d["late"], lambda d: d["all"] - d["late"]),
            ({"all": 94, "late": 26},),
            ({"all": 81, "late": 18},),
            ({"all": 77, "late": 35},),
            ({"all": 98, "late": 23},),
        ),
        (
            "inquiry resolution percent excluding transfers versus treating transfers as unresolved",
            (
                lambda n, t, done: 100 * done // (n - t),
                lambda n, t, done: 100 * done // n,
            ),
            (160, 40, 96),
            (200, 50, 105),
            (180, 60, 90),
            (240, 40, 174),
        ),
        (
            "help desk handling seconds per answered contact versus per agent on duty",
            (
                lambda total, contacts, agents: total // contacts,
                lambda total, contacts, agents: total // agents,
            ),
            (4320, 18, 6),
            (5250, 21, 7),
            (3960, 22, 5),
            (6720, 32, 8),
        ),
        (
            "survey promoter share versus net promoter score",
            (
                lambda good, mid, bad: 100 * good // (good + mid + bad),
                lambda good, mid, bad: 100 * (good - bad) // (good + mid + bad),
            ),
            (72, 17, 11),
            (110, 60, 30),
            (84, 24, 12),
            (51, 15, 14),
        ),
    )


def _workshop():
    return (
        (
            "stock rod length required with saw kerf versus without end trim and kerf",
            (
                lambda n, size, cut, trim: n * size + (n - 1) * cut + 2 * trim,
                lambda n, size, cut, trim: n * size,
            ),
            (12, 48, 3, 6),
            (15, 33, 4, 8),
            (17, 29, 2, 5),
            (9, 83, 5, 9),
        ),
        (
            "stack height compressed versus expanded in millimetres",
            (lambda r: r["n"] * (r["mm"] - 2), lambda r: r["n"] * (r["mm"] + 2)),
            ({"mm": 23, "n": 14},),
            ({"mm": 17, "n": 19},),
            ({"mm": 31, "n": 12},),
            ({"mm": 28, "n": 21},),
        ),
        (
            "roll length covered by parallel strips versus consecutive strips after lap joints",
            (
                lambda count, m, lap: m,
                lambda count, m, lap: count * m - (count - 1) * lap,
            ),
            (3, 172, 21),
            (4, 205, 18),
            (5, 158, 15),
            (2, 356, 24),
        ),
        (
            "machining seconds for the fast versus slow axis of a two speed feed",
            (
                lambda length, x, y: 60 * length // x,
                lambda length, x, y: 60 * length // y,
            ),
            (630, 180, 105),
            (850, 250, 150),
            (960, 320, 128),
            (728, 240, 140),
        ),
    )


def _computing():
    return (
        (
            "vector elements in real versus complex arrays of four byte components",
            (lambda s: _amount(s) // 4, lambda s: _amount(s) // 8),
            ("2432 bytes",),
            ("3800 bytes",),
            ("1568 bytes",),
            ("2928 bytes",),
        ),
        (
            "half open shards touched by a suffix versus complete shards before it",
            (
                lambda n, offset, size: _ceil(n, size) - offset // size,
                lambda n, offset, size: offset // size,
            ),
            (3620, 1355, 100),
            (7950, 3475, 150),
            (9650, 4330, 200),
            (6440, 1775, 110),
        ),
        (
            "sum of two codebook capacities versus usable codes after reserving a quarter of each",
            (
                lambda a, b: 2 ** int(a[:-1]) + 2 ** int(b[:-1]),
                lambda a, b: 3 * (2 ** (int(a[:-1]) - 2) + 2 ** (int(b[:-1]) - 2)),
            ),
            ("7b", "6b"),
            ("8b", "7b"),
            ("9b", "5b"),
            ("8b", "4b"),
        ),
        (
            "unbatched payload bytes versus padded bytes at alignment boundary",
            (lambda n, b, p: n * b, lambda n, b, p: n * p * _ceil(b, p)),
            (27, 19, 8),
            (14, 33, 16),
            (21, 17, 4),
            (18, 38, 8),
        ),
    )


def _garden():
    return (
        (
            "planter grid including boundary trees versus inner trees only",
            (lambda a, b: (a + 1) * (b + 1), lambda a, b: (a - 1) * (b - 1)),
            (21, 13),
            (16, 13),
            (25, 12),
            (27, 18),
        ),
        (
            "weekly irrigation litres for daily versus alternate day watering from Monday",
            (lambda r: r["L"] * 7, lambda r: r["L"] * 4),
            ({"L": 64},),
            ({"L": 47},),
            ({"L": 89},),
            ({"L": 35},),
        ),
        (
            "topsoil litres for a raised bed versus litres occupied by mulch",
            (lambda a, d, m: 10 * a * (d - m), lambda a, d, m: 10 * a * m),
            (5, 14, 4),
            (7, 11, 3),
            (4, 18, 6),
            (8, 15, 5),
        ),
        (
            "seeds to sow for target sprouts versus expected sprouts from the same seed count",
            (
                lambda count, pct: _ceil(100 * count, pct),
                lambda count, pct: count * pct // 100,
            ),
            (216, 80),
            (275, 88),
            (325, 65),
            (168, 75),
        ),
    )


def _dates():
    return (
        (
            "archive day measured from year start versus days remaining after today",
            (
                lambda s: f"D{date.fromisoformat(s).timetuple().tm_yday:03}",
                lambda s: (
                    f"D{(date(int(s[:4]), 12, 31) - date.fromisoformat(s)).days:03}"
                ),
            ),
            ("2024-03-12",),
            ("2027-11-20",),
            ("2028-05-31",),
            ("2031-07-18",),
        ),
        (
            "rental return date when pickup counts as day one versus day zero",
            (
                lambda s, n: (
                    date.fromisoformat(s) + timedelta(days=n - 1)
                ).isoformat(),
                lambda s, n: (date.fromisoformat(s) + timedelta(days=n)).isoformat(),
            ),
            ("2028-02-20", 10),
            ("2027-12-24", 11),
            ("2030-06-13", 25),
            ("2026-09-21", 13),
        ),
        (
            "monthly accounting period label for fiscal year starting in April versus October",
            (
                lambda y, m: f"{y - (m < 4)}P{(m - 4) % 12 + 1:02}",
                lambda y, m: f"{y - (m < 10)}P{(m - 10) % 12 + 1:02}",
            ),
            (2033, 5),
            (2031, 12),
            (2035, 3),
            (2029, 8),
        ),
        (
            "calendar reminder at local day start versus noon displayed in UTC for positive offsets",
            (
                lambda s, n: (
                    f"{date.fromisoformat(s) - timedelta(days=1)} {24 - n:02}Z"
                ),
                lambda s, n: f"{s} {12 - n:02}Z",
            ),
            ("2028-03-01", 9),
            ("2030-01-01", 4),
            ("2027-07-16", 7),
            ("2026-05-01", 3),
        ),
    )


def _labels():
    return (
        (
            "field notes reporting kilometres with metre remainder versus total metres",
            (
                lambda s: f"{_amount(s) // 1000}k{_amount(s) % 1000:03}m",
                lambda s: f"{_amount(s):05}m",
            ),
            ("3128 m",),
            ("5720 m",),
            ("7468 m",),
            ("1845 m",),
        ),
        (
            "electrical meter import and export versus gross and net exchange",
            (lambda i, e: f"I{i:03}E{e:03}", lambda i, e: f"G{i + e:03}N{i - e:03}"),
            (472, 236),
            (640, 87),
            (305, 144),
            (559, 271),
        ),
        (
            "fabric order in complete yards with inch remainder versus complete feet with inch remainder",
            (
                lambda s: f"{_amount(s) // 36:02}y{_amount(s) % 36:02}i",
                lambda s: f"{_amount(s) // 12:02}f{_amount(s) % 12:02}i",
            ),
            ("528 inches",),
            ("267 inches",),
            ("953 inches",),
            ("418 inches",),
        ),
        (
            "warehouse location using aisle and rack versus flat bin number with 24 racks per aisle",
            (
                lambda r: f"A{r['a']:02}R{r['r']:02}",
                lambda r: f"BIN{24 * (r['a'] - 1) + r['r']:03}",
            ),
            ({"a": 12, "r": 8},),
            ({"a": 24, "r": 17},),
            ({"a": 6, "r": 21},),
            ({"a": 31, "r": 4},),
        ),
    )


def factory() -> tuple:
    return (
        _transit()
        + _press()
        + _service()
        + _workshop()
        + _computing()
        + _garden()
        + _dates()
        + _labels()
    )
