"""R7641. Eight numerical families with four parameter settings apiece."""


def _fare(k):
    return (
        f"{k} outward trips versus {k} return trips",
        (lambda x, y: k * x + y, lambda x, y: x + k * y),
    )


def _border(k):
    return (
        f"inside versus outside rectangular border of width {k}",
        (lambda w, h: 2 * k * (w + h - 2 * k), lambda w, h: 2 * k * (w + h + 2 * k)),
    )


def _station(k):
    def departure(clock, advance):
        hour, minute = map(int, clock.split(":"))
        n = (hour * 60 + minute) // k + advance
        h, m = divmod(n * k, 60)
        return f"{h % 24:02}:{m:02}"

    return (
        f"current and following departure at {k} minute intervals",
        (lambda t: departure(t, 0), lambda t: departure(t, 1)),
    )


def _packing(a, b):
    return (
        f"complete packs and leftovers for sizes {a} versus {b}",
        (lambda n: divmod(n, a), lambda n: divmod(n, b)),
    )


def _residual(a, b):
    return (
        f"sensor residual magnitude against reference {a} versus {b}",
        (
            lambda x: tuple(abs(v - a) for v in x),
            lambda x: tuple(abs(v - b) for v in x),
        ),
    )


def _panels(k):
    return (
        f"complete versus touched squares on a grid of pitch {k}",
        (
            lambda w, h: (w // k) * (h // k),
            lambda w, h: ((w + k - 1) // k) * ((h + k - 1) // k),
        ),
    )


def _encoder(k):
    return (
        f"{k} bit binary versus reflected Gray position label",
        (lambda n: format(n, f"0{k}b"), lambda n: format(n ^ (n >> 1), f"0{k}b")),
    )


def _indicator(k):
    return (
        f"digit mask for at least {k} versus odd readings",
        (
            lambda x: "".join(str(int(v >= k)) for v in x),
            lambda x: "".join(str(v % 2) for v in x),
        ),
    )


def factory() -> tuple:
    """Supply four raw argument tuples without evaluating either tool."""
    return (
        (*_fare(2), (121, 134), (148, 115), (112, 135), (146, 128)),
        (*_fare(3), (138, 117), (122, 143), (144, 114), (119, 151)),
        (*_fare(4), (132, 148), (154, 116), (117, 142), (131, 126)),
        (*_fare(5), (148, 124), (137, 159), (113, 157), (152, 123)),
        (*_border(1), (31, 32), (41, 29), (35, 42), (36, 48)),
        (*_border(2), (28, 35), (38, 32), (39, 38), (33, 51)),
        (*_border(3), (26, 37), (39, 31), (33, 44), (45, 39)),
        (*_border(4), (29, 34), (43, 27), (52, 25), (31, 53)),
        (*_station(6), ("06:13",), ("09:29",), ("16:41",), ("22:58",)),
        (*_station(10), ("07:23",), ("11:39",), ("17:08",), ("23:54",)),
        (*_station(15), ("08:03",), ("12:22",), ("19:43",), ("20:52",)),
        (*_station(20), ("05:14",), ("13:31",), ("18:46",), ("21:47",)),
        (*_packing(10, 12), (243,), (376,), (497,), (604,)),
        (*_packing(20, 24), (494,), (615,), (736,), (857,)),
        (*_packing(30, 36), (554,), (735,), (916,), (1097,)),
        (*_packing(40, 48), (982,), (1223,), (1464,), (1705,)),
        (
            *_residual(20, 23),
            ([18, 22, 26],),
            ([21, 25, 16],),
            ([24, 19, 23],),
            ([27, 20, 17],),
        ),
        (
            *_residual(31, 35),
            ([32, 33, 36],),
            ([28, 37, 30],),
            ([34, 26, 38],),
            ([31, 39, 35],),
        ),
        (
            *_residual(45, 50),
            ([44, 49, 46],),
            ([47, 45, 52],),
            ([50, 42, 48],),
            ([53, 51, 43],),
        ),
        (
            *_residual(67, 73),
            ([67, 68, 70],),
            ([64, 69, 73],),
            ([74, 71, 66],),
            ([72, 75, 65],),
        ),
        (*_panels(3), (31, 37), (40, 46), (49, 55), (58, 64)),
        (*_panels(4), (45, 53), (57, 65), (69, 77), (81, 89)),
        (*_panels(5), (61, 71), (76, 86), (91, 101), (106, 116)),
        (*_panels(6), (79, 91), (97, 109), (115, 127), (133, 145)),
        (*_encoder(8), (131,), (130,), (132,), (136,)),
        (*_encoder(9), (261,), (262,), (265,), (266,)),
        (*_encoder(10), (515,), (519,), (523,), (527,)),
        (*_encoder(11), (1026,), (1030,), (1034,), (1038,)),
        (
            *_indicator(3),
            ([0, 0, 1, 4],),
            ([0, 1, 4, 4],),
            ([0, 3, 1, 4],),
            ([1, 4, 4, 4],),
        ),
        (
            *_indicator(4),
            ([6, 2, 3, 6],),
            ([2, 3, 5, 6],),
            ([6, 5, 2, 6],),
            ([3, 6, 6, 6],),
        ),
        (
            *_indicator(5),
            ([0, 1, 6, 5],),
            ([1, 1, 0, 6],),
            ([0, 5, 1, 1],),
            ([1, 6, 5, 0],),
        ),
        (
            *_indicator(6),
            ([4, 4, 3, 8],),
            ([8, 3, 8, 8],),
            ([4, 7, 3, 8],),
            ([3, 7, 8, 8],),
        ),
    )
