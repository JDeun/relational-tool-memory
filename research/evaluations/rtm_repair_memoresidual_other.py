"""R7753. Independent practical calculations and fixed-width labels."""

from datetime import date, timedelta
from math import gcd


def _count(s):
    return int(s.split()[0])


def _time(minutes):
    hours, minute = divmod(minutes, 60)
    return f"{hours % 24:02}:{minute:02}"


def _audience():
    return (
        (
            "rn newsletter opens counting repeat views versus distinct readers",
            (
                lambda n, percent, repeats: n * percent // 100 + repeats,
                lambda n, percent, repeats: n * percent // 100,
            ),
            (75000, 32, 5400),
            (62000, 45, 8220),
            (84000, 25, 3910),
            (56000, 40, 6680),
        ),
        (
            "rn subscriber months billed for active accounts versus inactive discounts at half rate",
            (
                lambda live, paused, n: live * n,
                lambda live, paused, n: live * n + paused * n // 2,
            ),
            (4250, 610, 8),
            (6720, 840, 5),
            (3950, 720, 12),
            (5380, 490, 6),
        ),
        (
            "rn survey full sample estimate versus projection after discarding duplicate responses",
            (
                lambda yes, number, duplicates, pop: pop * yes // number,
                lambda yes, number, duplicates, pop: pop * yes // (number - duplicates),
            ),
            (120, 300, 50, 60000),
            (240, 400, 25, 50000),
            (180, 500, 50, 70000),
            (315, 600, 75, 80000),
        ),
        (
            "rn sponsorship cents under a base guarantee versus guarantee plus impressions",
            (
                lambda minimum, rate, k: max(minimum, rate * k),
                lambda minimum, rate, k: minimum + rate * k,
            ),
            (18500, 34, 450),
            (12400, 50, 520),
            (21000, 28, 675),
            (16100, 60, 710),
        ),
    )


def _instrument():
    return (
        (
            "rn sensor counts with calibration offset before versus after amplification",
            (
                lambda raw, gain, bias: (raw - bias) * gain,
                lambda raw, gain, bias: raw * gain - bias,
            ),
            (820, 35, 12),
            (670, 42, 25),
            (915, 26, 18),
            (724, 55, 14),
        ),
        (
            "rn daily log samples with one reading per second versus one per two seconds",
            (lambda s: 3600 * _count(s), lambda s: 1800 * _count(s)),
            ("13 hours",),
            ("22 hours",),
            ("16 hours",),
            ("19 hours",),
        ),
        (
            "rn anemometer travel metres under mean versus peak speed in centimetres per second",
            (lambda cm, peak, h: cm * 36 * h, lambda cm, peak, h: peak * 36 * h),
            (180, 245, 4),
            (260, 385, 3),
            (125, 192, 8),
            (215, 342, 6),
        ),
        (
            "rn encoder pulse count per minute from rising edges versus both edges",
            (lambda rpm, marks: rpm * marks, lambda rpm, marks: 2 * rpm * marks),
            (825, 32),
            (1050, 24),
            (740, 48),
            (1290, 30),
        ),
    )


def _recording():
    return (
        (
            "rn programme frames after joining clips with hard cuts versus overlapping dissolves",
            (
                lambda n, frames, fade: n * frames,
                lambda n, frames, fade: n * frames - (n - 1) * fade,
            ),
            (15, 2100, 25),
            (22, 1350, 30),
            (18, 2600, 40),
            (11, 3200, 18),
        ),
        (
            "rn total media frames in 25 fps recording versus 50 fps recording",
            (lambda n: _count(n) * 25, lambda n: _count(n) * 50),
            ("745 seconds",),
            ("1495 seconds",),
            ("1268 seconds",),
            ("986 seconds",),
        ),
        (
            "rn bitmap bytes for packed one bit rows versus four byte row alignment",
            (lambda w, h: (w + 7) // 8 * h, lambda w, h: (w + 31) // 32 * 4 * h),
            (520, 370),
            (783, 410),
            (846, 525),
            (1160, 360),
        ),
        (
            "rn stereo capture samples per channel with versus without recording lead in",
            (lambda secs, ms: secs * 48000 + 48 * ms, lambda secs, ms: secs * 48000),
            (7, 250),
            (11, 375),
            (6, 150),
            (16, 125),
        ),
    )


def _interiors():
    return (
        (
            "rn rectangular table top square centimetres versus cloth with overhang",
            (lambda a, b, d: a * b, lambda a, b, d: (a + 2 * d) * (b + 2 * d)),
            (175, 90, 15),
            (210, 110, 20),
            (160, 115, 25),
            (185, 125, 10),
        ),
        (
            "rn floor area available after placing desk versus desk plus storage unit",
            (
                lambda size, w, h, extra: size - w * h,
                lambda size, w, h, extra: size - w * h - extra,
            ),
            (81000, 130, 60, 6400),
            (92500, 155, 80, 7200),
            (76000, 120, 75, 4150),
            (69500, 145, 70, 5500),
        ),
        (
            "rn curtain fabric area with double fullness versus pleats adding half the width",
            (
                lambda width, drop: width * drop * 2,
                lambda width, drop: width * drop * 3 // 2,
            ),
            (125, 190),
            (168, 210),
            (195, 160),
            (142, 225),
        ),
        (
            "rn cabinet storage volume in cubic centimetres before versus after subtracting drawer sides",
            (
                lambda w, d, h, t: w * d * h,
                lambda w, d, h, t: (w - 2 * t) * (d - 2 * t) * h,
            ),
            (56, 42, 22, 2),
            (64, 50, 19, 3),
            (48, 45, 21, 1),
            (75, 36, 24, 2),
        ),
    )


def _operations():
    return (
        (
            "rn machine cycle time in milliseconds for parallel versus pipelined jobs with startup",
            (
                lambda count, stage, init: init + stage,
                lambda count, stage, init: init + stage * count,
            ),
            (5, 6250, 7800),
            (8, 4310, 12600),
            (4, 9800, 14300),
            (6, 7340, 9620),
        ),
        (
            "rn order throughput for full shifts versus excluding a daily changeover",
            (
                lambda days, rate, h, gap: days * rate * h,
                lambda days, rate, h, gap: days * rate * (h - gap),
            ),
            (16, 260, 10, 1),
            (25, 315, 8, 2),
            (21, 220, 12, 3),
            (18, 375, 9, 1),
        ),
        (
            "rn production lot raw mass versus mass after rejecting an integer number of units",
            (lambda n, g, scrap: n * g, lambda n, g, scrap: (n - scrap) * g),
            (980, 45, 32),
            (1240, 38, 45),
            (670, 72, 24),
            (850, 65, 18),
        ),
        (
            "rn shipment quote in cents for base charge plus distance versus per pallet distance",
            (
                lambda km, base, rate, n: base + km * rate,
                lambda km, base, rate, n: base + km * rate * n,
            ),
            (230, 7600, 18, 5),
            (385, 10200, 24, 3),
            (445, 8500, 15, 6),
            (198, 12600, 35, 4),
        ),
    )


def _catalogue():
    return (
        (
            "rn catalogue price label by single unit versus complete case with volume allowance",
            (
                lambda cents, n: f"{cents:05}ct",
                lambda cents, n: f"{cents * n * 9 // 10:05}ct",
            ),
            (675, 12),
            (1420, 8),
            (825, 20),
            (1960, 5),
        ),
        (
            "rn serial label with check digit from sum versus weighted digit sum",
            (
                lambda s: f"{s}-{sum(map(int, s)) % 10}",
                lambda s: f"{s}-{sum(i * int(ch) for i, ch in enumerate(s, 1)) % 10}",
            ),
            ("48206",),
            ("73142",),
            ("20651",),
            ("91483",),
        ),
        (
            "rn shelf location as row and column in row major versus column major order",
            (
                lambda n, w, h: f"R{n // w + 1:02}C{n % w + 1:02}",
                lambda n, w, h: f"R{n % h + 1:02}C{n // h + 1:02}",
            ),
            (146, 19, 13),
            (252, 22, 17),
            (189, 16, 20),
            (375, 26, 18),
        ),
        (
            "rn equipment label based on rated power versus observed draw",
            (
                lambda capacity, pct: f"{capacity:04}W",
                lambda capacity, pct: f"{capacity * pct // 100:04}W",
            ),
            (1520, 65),
            (2380, 45),
            (960, 85),
            (1140, 70),
        ),
    )


def _appointments():
    return (
        (
            "rn meeting slot start versus end centred on requested time",
            (
                lambda h, m, n: _time(h * 60 + m - n // 2),
                lambda h, m, n: _time(h * 60 + m + n // 2),
            ),
            (11, 35, 50),
            (16, 10, 90),
            (9, 28, 40),
            (13, 52, 60),
        ),
        (
            "rn first versus last appointment at quarter hour boundaries inside office hours",
            (
                lambda h, a, end, b: _time(h * 60 + (a + 14) // 15 * 15),
                lambda h, a, end, b: _time(end * 60 + b // 15 * 15),
            ),
            (8, 7, 16, 52),
            (9, 32, 19, 20),
            (7, 26, 17, 34),
            (10, 5, 18, 6),
        ),
        (
            "rn delivery reminder three calendar days versus two weeks before scheduled dispatch",
            (
                lambda s: (date.fromisoformat(s) - timedelta(days=3)).isoformat(),
                lambda s: (date.fromisoformat(s) - timedelta(days=14)).isoformat(),
            ),
            ("2029-01-08",),
            ("2028-03-03",),
            ("2031-06-12",),
            ("2027-10-02",),
        ),
        (
            "rn month planner first versus last Monday of the month",
            (lambda y, m: _monday(y, m, False), lambda y, m: _monday(y, m, True)),
            (2030, 7),
            (2032, 2),
            (2026, 11),
            (2028, 5),
        ),
    )


def _monday(y, m, last):
    start = date(y, m, 1)
    if last:
        end = (start + timedelta(days=32)).replace(day=1) - timedelta(days=1)
        return (end - timedelta(days=end.weekday())).isoformat()
    return (start + timedelta(days=(-start.weekday()) % 7)).isoformat()


def _units():
    return (
        (
            "rn label parcel weight in grams versus milligrams",
            (lambda s: f"{_count(s):06} g", lambda s: f"{_count(s) * 1000:05} mg"),
            ("43 g",),
            ("16 g",),
            ("82 g",),
            ("65 g",),
        ),
        (
            "rn display ratio reduced to lowest terms versus scaled to a hundred horizontal units",
            (
                lambda w, h: f"{w // gcd(w, h):03}:{h // gcd(w, h):03}",
                lambda w, h: f"100:{100 * h // w:03}",
            ),
            (1360, 768),
            (1440, 900),
            (1152, 864),
            (1680, 1008),
        ),
        (
            "rn commute pace seconds per kilometre versus seconds per five hundred metres",
            (
                lambda mins, km: f"{60 * mins // km:04}s",
                lambda mins, km: f"{30 * mins // km:04}s",
            ),
            (78, 12),
            (95, 19),
            (84, 15),
            (110, 20),
        ),
        (
            "rn field distance marker as chains of twenty metres versus posts every fifty metres",
            (
                lambda s: f"{_count(s) // 20:03}+{_count(s) % 20:02}",
                lambda s: f"{_count(s) // 50:03}+{_count(s) % 50:02}",
            ),
            ("1573 metres",),
            ("2938 metres",),
            ("5629 metres",),
            ("4284 metres",),
        ),
    )


def factory() -> tuple:
    return (
        _audience()
        + _instrument()
        + _recording()
        + _interiors()
        + _operations()
        + _catalogue()
        + _appointments()
        + _units()
    )
