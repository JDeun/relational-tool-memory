"""R7719. Independent office, household and software tool comparisons."""

from itertools import pairwise


def num(s):
    return int(s.split()[0])


def ceildiv(n, k):
    return (n + k - 1) // k


def clock(n):
    return f"{n // 60:02}:{n % 60:02}"


def decimal_hours(n):
    cents = (n * 100 + 30) // 60
    return f"{cents // 100:02}.{cents % 100:02}"


def price(n):
    return f"{n // 100}.{n % 100:02}"


def _reservations():
    return (
        (
            "meeting minutes booked in either calendar versus exactly one calendar",
            (
                lambda a, b, overlap: a + b - overlap,
                lambda a, b, overlap: a + b - 2 * overlap,
            ),
            (85, 73, 16),
            (101, 64, 18),
            (92, 87, 15),
            (106, 74, 24),
        ),
        (
            "room hire started quarter hours versus completed half hours in minutes",
            (lambda s: ceildiv(num(s), 15) * 15, lambda s: num(s) // 30 * 30),
            ("186 min",),
            ("304 min",),
            ("143 min",),
            ("258 min",),
        ),
        (
            "guides required at fifteen versus twenty five people per group",
            (lambda s: ceildiv(num(s), 15), lambda s: ceildiv(num(s), 25)),
            ("472 guests",),
            ("336 guests",),
            ("615 guests",),
            ("528 guests",),
        ),
        (
            "tickets confirmed at booking versus projected admissions after no shows",
            (
                lambda n, loss, walk: n,
                lambda n, loss, walk: n * (100 - loss) // 100 + walk,
            ),
            (480, 15, 26),
            (750, 8, 92),
            (560, 25, 71),
            (315, 20, 18),
        ),
    )


def _supplies():
    return (
        (
            "dough hydration as baker percentage versus water fraction of dough",
            (
                lambda water, flour: 100 * water // flour,
                lambda water, flour: 100 * water // (water + flour),
            ),
            (350, 500),
            (260, 400),
            (360, 450),
            (150, 300),
        ),
        (
            "bottle deposit paid versus refunded in cents",
            (
                lambda bought, returned, cents: bought * cents,
                lambda bought, returned, cents: returned * cents,
            ),
            (32, 15, 20),
            (45, 41, 10),
            (29, 19, 25),
            (52, 33, 15),
        ),
        (
            "edible grams after trimming versus cooked weight after moisture loss",
            (
                lambda raw, trim, loss: raw - trim,
                lambda raw, trim, loss: (raw - trim) * (100 - loss) // 100,
            ),
            (760, 110, 20),
            (530, 50, 15),
            (990, 145, 10),
            (645, 70, 12),
        ),
        (
            "whole portions by calorie allowance versus available ingredients",
            (
                lambda energy, kcal, stock, grams: energy // kcal,
                lambda energy, kcal, stock, grams: stock // grams,
            ),
            (7200, 300, 5100, 150),
            (4400, 200, 3250, 125),
            (6500, 200, 6100, 200),
            (8500, 230, 5400, 120),
        ),
    )


def _project():
    return (
        (
            "three point PERT duration versus simple three point average",
            (lambda a, m, b: (a + 4 * m + b) // 6, lambda a, m, b: (a + m + b) // 3),
            (12, 24, 48),
            (25, 31, 73),
            (16, 28, 64),
            (40, 58, 64),
        ),
        (
            "earned leave in hours versus hours remaining after approved requests",
            (
                lambda months, rate, taken: months * rate,
                lambda months, rate, taken: months * rate - taken,
            ),
            (18, 11, 55),
            (26, 9, 92),
            (15, 14, 37),
            (22, 12, 64),
        ),
        (
            "project delay penalty at flat daily rate versus escalating daily rate",
            (
                lambda days, base, step: days * base,
                lambda days, base, step: days * base + step * days * (days - 1) // 2,
            ),
            (7, 42, 5),
            (9, 26, 4),
            (5, 71, 8),
            (12, 24, 7),
        ),
        (
            "issue throughput counting resolutions versus net backlog reduction",
            (
                lambda initial, new, end: initial + new - end,
                lambda initial, new, end: initial - end,
            ),
            (175, 24, 142),
            (235, 42, 208),
            (118, 19, 79),
            (220, 33, 165),
        ),
    )


def _pipeline():
    return (
        (
            "unpivoted cells before versus after omitting missing values",
            (
                lambda rows, cols, ids, missing: rows * (cols - ids),
                lambda rows, cols, ids, missing: rows * (cols - ids) - missing,
            ),
            (87, 10, 2, 67),
            (135, 8, 3, 78),
            (57, 12, 1, 45),
            (98, 9, 2, 109),
        ),
        (
            "row counts for left versus full outer join with known match multiplicity",
            (
                lambda matches, left, right: matches + left,
                lambda matches, left, right: matches + left + right,
            ),
            (425, 83, 102),
            (360, 96, 65),
            (780, 44, 97),
            (532, 55, 107),
        ),
        (
            "database row groups touched by inclusive versus exclusive end offsets",
            (
                lambda start, stop, size: stop // size - start // size + 1,
                lambda start, stop, size: (stop - 1) // size - start // size + 1,
            ),
            (150, 2000, 100),
            (224, 3360, 120),
            (95, 1400, 100),
            (612, 5400, 150),
        ),
        (
            "serialized fixed records with per row versus per batch byte header",
            (lambda n, width, h: n * (width + h), lambda n, width, h: n * width + h),
            (23, 18, 4),
            (12, 37, 8),
            (34, 14, 6),
            (15, 43, 5),
        ),
    )


def _quality():
    return (
        (
            "false alarm share of negatives versus false discovery share of alerts",
            (
                lambda fp, tn, tp: 100 * fp // (fp + tn),
                lambda fp, tn, tp: 100 * fp // (fp + tp),
            ),
            (24, 76, 56),
            (35, 65, 105),
            (19, 81, 31),
            (42, 58, 108),
        ),
        (
            "daily lower versus upper hinge of four sorted observations",
            (lambda x: sum(sorted(x)[:2]) // 2, lambda x: sum(sorted(x)[2:]) // 2),
            ([52, 26, 38, 84],),
            ([17, 65, 41, 79],),
            ([90, 44, 24, 72],),
            ([19, 58, 76, 27],),
        ),
        (
            "mean absolute successive change versus sum of positive changes",
            (
                lambda x: sum(abs(a - b) for a, b in pairwise(x)) // 3,
                lambda x: sum(max(b - a, 0) for a, b in pairwise(x)),
            ),
            ([15, 58, 32, 71],),
            ([53, 22, 69, 48],),
            ([20, 45, 17, 66],),
            ([67, 41, 73, 52],),
        ),
        (
            "audit error share before versus after correcting confirmed mistakes",
            (
                lambda n, bad, fixed: 100 * bad // n,
                lambda n, bad, fixed: 100 * (bad - fixed) // n,
            ),
            (200, 72, 44),
            (125, 50, 25),
            (180, 81, 27),
            (250, 95, 50),
        ),
    )


def _media():
    return (
        (
            "video frames kept versus skipped in a one in three preview",
            (lambda s: ceildiv(num(s), 3), lambda s: num(s) - ceildiv(num(s), 3)),
            ("681 frames",),
            ("497 frames",),
            ("965 frames",),
            ("1201 frames",),
        ),
        (
            "square image tiles along the longer side versus union of one tile row and one column",
            (
                lambda w, h, t: ceildiv(max(w, h), t),
                lambda w, h, t: ceildiv(w, t) + ceildiv(h, t) - 1,
            ),
            (1280, 960, 64),
            (1920, 1080, 80),
            (1500, 720, 60),
            (2048, 1536, 64),
        ),
        (
            "PCM excerpt frames removed by trimming both ends versus frames retained",
            (lambda total, a, b: a + b, lambda total, a, b: total - a - b),
            (812, 122, 91),
            (960, 130, 125),
            (745, 104, 93),
            (903, 155, 165),
        ),
        (
            "worker lifetime remaining before versus after one heartbeat renewal",
            (
                lambda ttl, age, extension: ttl - age,
                lambda ttl, age, extension: ttl - age + extension,
            ),
            (900, 330, 95),
            (720, 284, 120),
            (840, 365, 82),
            (600, 155, 210),
        ),
    )


def _utilities():
    return (
        (
            "paint litres for one coat on walls versus adding the ceiling",
            (
                lambda w, h, z, coverage: ceildiv(2 * z * (w + h), coverage),
                lambda w, h, z, coverage: ceildiv(2 * z * (w + h) + w * h, coverage),
            ),
            (12, 8, 4, 10),
            (15, 11, 5, 9),
            (14, 9, 3, 8),
            (20, 12, 4, 8),
        ),
        (
            "road lane length open versus closed during works",
            (
                lambda metres, lanes, closed: metres * (lanes - closed),
                lambda metres, lanes, closed: metres * closed,
            ),
            (180, 4, 1),
            (143, 5, 2),
            (215, 3, 2),
            (115, 6, 2),
        ),
        (
            "water remaining after simultaneous fill and draw versus draw alone",
            (
                lambda initial, fill, draw, minutes: initial + (fill - draw) * minutes,
                lambda initial, fill, draw, minutes: initial - draw * minutes,
            ),
            (620, 12, 9, 25),
            (810, 7, 14, 18),
            (470, 15, 8, 23),
            (530, 9, 13, 16),
        ),
        (
            "projecting new occupancy after inbound riders versus after both stops",
            (
                lambda riders, on, off: riders + on,
                lambda riders, on, off: riders + on - off,
            ),
            (342, 74, 106),
            (267, 53, 88),
            (451, 128, 54),
            (386, 75, 63),
        ),
    )


def _labels():
    return (
        (
            "decimal hours displayed as clock duration versus hundredths",
            (lambda s: clock(num(s)), lambda s: decimal_hours(num(s))),
            ("495 min",),
            ("763 min",),
            ("287 min",),
            ("934 min",),
        ),
        (
            "shipping date compact year month versus abbreviated fiscal quarter",
            (lambda y, m: f"{y}-{m:02}", lambda y, m: f"{y}-Q{(m + 2) // 3}"),
            (2027, 4),
            (2024, 11),
            (2028, 8),
            (2022, 2),
        ),
        (
            "goods label retail price versus net of coupon in cents",
            (lambda n, c: price(n), lambda n, c: price(n - c)),
            (4629, 411),
            (7510, 630),
            (1945, 250),
            (8290, 995),
        ),
        (
            "clock dial bearing from hour marks versus minute marks",
            (lambda h, m: f"{30 * (h % 12):03}deg", lambda h, m: f"{6 * m:03}deg"),
            (14, 37),
            (19, 44),
            (9, 17),
            (22, 8),
        ),
    )


def factory() -> tuple:
    return (
        _reservations()
        + _supplies()
        + _project()
        + _pipeline()
        + _quality()
        + _media()
        + _utilities()
        + _labels()
    )
