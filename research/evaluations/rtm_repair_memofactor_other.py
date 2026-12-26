"""R7686. Eight families of held-out quantitative and display tasks."""

from math import comb, factorial, isqrt


def _number(label):
    return int(label.split()[0])


def _bracket(label):
    n = _number(label)
    return 1 << (n - 1).bit_length()


def _sports():
    return (
        (
            "single round robin versus knockout matches",
            (lambda s: comb(_number(s), 2), lambda s: _number(s) - 1),
            ("13 teams",),
            ("11 teams",),
            ("14 teams",),
            ("12 teams",),
        ),
        (
            "opening byes versus played ties in a knockout bracket",
            (
                lambda s: _bracket(s) - _number(s),
                lambda s: _number(s) - _bracket(s) // 2,
            ),
            ("88 clubs",),
            ("101 clubs",),
            ("79 clubs",),
            ("112 clubs",),
        ),
        (
            "rugby union versus league points from tries conversions and penalties",
            (
                lambda x: 5 * x[0] + 2 * x[1] + 3 * x[2],
                lambda x: 4 * x[0] + 2 * x[1] + 2 * x[2],
            ),
            ((4, 3, 2),),
            ((6, 4, 3),),
            ((3, 1, 4),),
            ((5, 5, 2),),
        ),
        (
            "field goal percentage versus effective field goal percentage",
            (
                lambda made, shots, threes: 100 * made // shots,
                lambda made, shots, threes: 50 * (2 * made + threes) // shots,
            ),
            (17, 42, 6),
            (9, 25, 5),
            (21, 48, 9),
            (15, 31, 6),
        ),
    )


def _slots(n, length):
    return comb(n - length + 2, 2)


def _events():
    return (
        (
            "two guests from different teams versus at least one from the host",
            (lambda x: x[0] * x[1], lambda x: x[0] * x[1] + comb(x[0], 2)),
            ((14, 16),),
            ((19, 12),),
            ((23, 15),),
            ((12, 22),),
        ),
        (
            "round table arrangements in available rooms with hosts together versus apart",
            (
                lambda s, r: 2 * r * factorial(_number(s) - 2),
                lambda s, r: r * (_number(s) - 3) * factorial(_number(s) - 2),
            ),
            ("6 guests", 3),
            ("6 guests", 5),
            ("7 guests", 2),
            ("6 guests", 7),
        ),
        (
            "stage patterns lighting exactly versus at most the requested number",
            (
                lambda s, k: comb(_number(s), k),
                lambda s, k: sum(comb(_number(s), j) for j in range(k + 1)),
            ),
            ("9 lamps", 4),
            ("11 lamps", 4),
            ("10 lamps", 3),
            ("12 lamps", 3),
        ),
        (
            "contiguous bookings at least versus under the minimum duration",
            (
                lambda s, k: _slots(_number(s), k),
                lambda s, k: comb(_number(s) + 1, 2) - _slots(_number(s), k),
            ),
            ("13 slots", 5),
            ("14 slots", 7),
            ("16 slots", 6),
            ("12 slots", 3),
        ),
    )


def _ceil(n, d):
    return (n + d - 1) // d


def _print():
    return (
        (
            "booklet page imposed alongside versus facing in the bound book",
            (
                lambda pages, p: pages + 1 - p,
                lambda pages, p: p - 1 if p % 2 else p + 1,
            ),
            (88, 34),
            (96, 71),
            (64, 29),
            (76, 44),
        ),
        (
            "duplex sheets starting each copy on a fresh front versus continuous",
            (lambda n, c: _ceil(n, 2) * c, lambda n, c: _ceil(n * c, 2)),
            (37, 8),
            (63, 5),
            (43, 9),
            (87, 4),
        ),
        (
            "fixed pitch lines with every line indented versus only the first",
            (lambda n, w, i: _ceil(n, w - i), lambda n, w, i: _ceil(n + i, w)),
            (786, 42, 7),
            (1280, 50, 10),
            (1458, 40, 9),
            (936, 32, 6),
        ),
        (
            "decimal page digits in natural versus three place numbering",
            (
                lambda s: sum(len(str(j)) for j in range(1, _number(s) + 1)),
                lambda s: 3 * _number(s),
            ),
            ("145 pages",),
            ("218 pages",),
            ("118 pages",),
            ("186 pages",),
        ),
    )


def _texels(s):
    w, h = map(int, s.split("x"))
    total = w * h
    while max(w, h) > 1:
        w, h = max(1, w // 2), max(1, h // 2)
        total += w * h
    return total


def _graphics():
    return (
        (
            "texels in base image versus complete mip chain",
            (lambda s: int(s.split("x")[0]) * int(s.split("x")[1]), _texels),
            ("16x8",),
            ("24x12",),
            ("16x16",),
            ("32x16",),
        ),
        (
            "alpha blend with opacity belonging to first versus second layer",
            (
                lambda a, b, p: (p * a + (100 - p) * b) // 100,
                lambda a, b, p: (p * b + (100 - p) * a) // 100,
            ),
            (220, 120, 25),
            (238, 118, 75),
            (165, 245, 40),
            (190, 130, 20),
        ),
        (
            "multiply versus screen blend of two byte intensities",
            (
                lambda x, y: x * y // 255,
                lambda x, y: 255 - (255 - x) * (255 - y) // 255,
            ),
            (204, 180),
            (170, 225),
            (210, 153),
            (225, 187),
        ),
        (
            "leading five versus six bits of a channel byte",
            (lambda s: int(s[1:], 16) >> 3, lambda s: int(s[1:], 16) >> 2),
            ("#A5",),
            ("#67",),
            ("#F0",),
            ("#8F",),
        ),
    )


def _inventory():
    return (
        (
            "economic order quantity on a 360 day year versus reorder point",
            (
                lambda d, lead, fee, hold: isqrt(720 * d * fee // hold),
                lambda d, lead, fee, hold: d * lead,
            ),
            (25, 7, 9, 5),
            (40, 5, 12, 6),
            (16, 8, 10, 8),
            (45, 6, 25, 9),
        ),
        (
            "order fill percentage versus individual unit fill percentage",
            (
                lambda oc, ot, uc, ut: 100 * oc // ot,
                lambda oc, ot, uc, ut: 100 * uc // ut,
            ),
            (72, 90, 456, 480),
            (39, 60, 782, 850),
            (99, 110, 792, 900),
            (51, 75, 771, 900),
        ),
        (
            "two lot inventory expense using FIFO versus LIFO",
            (
                lambda n, m, a, b, s: a * min(n, s) + b * max(0, s - n),
                lambda n, m, a, b, s: b * min(m, s) + a * max(0, s - m),
            ),
            (12, 8, 24, 31, 15),
            (7, 14, 35, 28, 18),
            (16, 9, 15, 22, 19),
            (11, 13, 29, 19, 16),
        ),
        (
            "mixed two plus three gift kits versus separate twin and triple packs",
            (lambda a, b: min(a // 2, b // 3), lambda a, b: a // 2 + b // 3),
            (53, 87),
            (74, 48),
            (65, 115),
            (96, 62),
        ),
    )


def _utilities():
    return (
        (
            "four digit meter use versus distance to next thousand",
            (lambda a, b: (b - a) % 10000, lambda a, b: 1000 - b % 1000),
            (9812, 241),
            (2074, 2438),
            (4841, 5529),
            (6350, 6838),
        ),
        (
            "roof rainfall litres collected versus lost",
            (
                lambda mm, area, p: mm * area * p // 100,
                lambda mm, area, p: mm * area * (100 - p) // 100,
            ),
            (11, 80, 70),
            (8, 125, 85),
            (15, 64, 65),
            (12, 75, 60),
        ),
        (
            "watt hours generated versus delivered after inverter clipping",
            (lambda w, m, cap: w * m // 60, lambda w, m, cap: min(w, cap) * m // 60),
            (240, 150, 200),
            (360, 90, 300),
            (180, 240, 160),
            (285, 120, 235),
        ),
        (
            "mixed water temperature with measured versus equal volumes",
            (
                lambda a, v, b, u: (a * v + b * u) // (v + u),
                lambda a, v, b, u: (a + b) // 2,
            ),
            (20, 3, 52, 1),
            (64, 2, 34, 3),
            (25, 3, 55, 2),
            (48, 1, 72, 3),
        ),
    )


def _crossings(s, vertices):
    from math import gcd

    dx, dy = map(int, s.split("x"))
    steps = gcd(dx, dy)
    return steps + 1 if vertices else dx + dy - steps


def _surveys():
    return (
        (
            "lattice points on a diagonal versus grid cells traversed",
            (lambda s: _crossings(s, True), lambda s: _crossings(s, False)),
            ("36x48",),
            ("27x45",),
            ("30x50",),
            ("44x33",),
        ),
        (
            "small versus reflex angle between survey bearings",
            (
                lambda a, b: f"{min(abs(a - b), 360 - abs(a - b)):03}deg",
                lambda a, b: f"{max(abs(a - b), 360 - abs(a - b)):03}deg",
            ),
            (354, 23),
            (112, 264),
            (313, 109),
            (74, 136),
        ),
        (
            "rise as percent of horizontal run versus sloping length",
            (lambda h, r: 100 * h // r, lambda h, r: 100 * h // isqrt(h * h + r * r)),
            (75, 100),
            (45, 108),
            (63, 216),
            (96, 180),
        ),
        (
            "level instrument elevation versus surveyed ground elevation",
            (
                lambda mark, back, fore: mark + back,
                lambda mark, back, fore: mark + back - fore,
            ),
            (427, 86, 65),
            (635, 74, 54),
            (318, 102, 81),
            (561, 59, 93),
        ),
    )


def _pitch(s, offset):
    octave, i = divmod(int(s[1:]), 12)
    name = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")[i]
    return name + str(octave - offset)


def _film(n, size):
    feet, frames = divmod(n, size)
    return f"{feet:02}+{frames:02}"


def _duration(seconds):
    m, s = divmod(seconds, 60)
    return f"{m:02}:{s:02}"


def _notations():
    return (
        (
            "MIDI pitches with middle C labelled C4 versus C3",
            (lambda s: _pitch(s, 1), lambda s: _pitch(s, 2)),
            ("M60",),
            ("M69",),
            ("M47",),
            ("M77",),
        ),
        (
            "footage plus frame count for 16 versus 40 frames per foot",
            (lambda n: _film(n, 16), lambda n: _film(n, 40)),
            (634,),
            (1289,),
            (879,),
            (1013,),
        ),
        (
            "dimension with tolerance versus closed interval of allowed sizes",
            (
                lambda x: f"{x[0]} +/- {x[1]}",
                lambda x: f"[{x[0] - x[1]}, {x[0] + x[1]}]",
            ),
            ((51, 6),),
            ((82, 3),),
            ((37, 8),),
            ((64, 4),),
        ),
        (
            "quarter note versus dotted quarter note passage at stated quarter tempo",
            (
                lambda bpm, n: _duration(60 * n // bpm),
                lambda bpm, n: _duration(90 * n // bpm),
            ),
            (120, 188),
            (96, 176),
            (150, 400),
            (80, 232),
        ),
    )


def factory() -> tuple:
    return (
        _sports()
        + _events()
        + _print()
        + _graphics()
        + _inventory()
        + _utilities()
        + _surveys()
        + _notations()
    )
