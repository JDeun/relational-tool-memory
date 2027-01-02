"""R7536. Numerical and structural contrasts with independent historical calls."""

from math import comb

from rtm_repair_memobind_numeric import _pair


def _roman(n, compact):
    out = ""
    for amount, mark in (
        (50, "L"),
        (40, "XL"),
        (10, "X"),
        (9, "IX"),
        (5, "V"),
        (4, "IV"),
        (1, "I"),
    ):
        if compact or len(mark) == 1:
            count, n = divmod(n, amount)
            out += mark * count
    return out


def _tile(w, h, center):
    edge = "#" * w
    middle = "#" + center * (w - 2) + "#"
    return "/".join([edge, *([middle] * (h - 2)), edge])


def _degree(word, suffix):
    if word.endswith("y"):
        word = word[:-1] + "i"
    elif word.endswith("e"):
        word = word[:-1]
    return word + suffix


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            (
                "photo pixels kept after cropping a border",
                lambda w, h, k: (w - 2 * k) * (h - 2 * k),
            ),
            (
                "photo pixels removed as a border",
                lambda w, h, k: 2 * k * (w + h - 2 * k),
            ),
            (45, 35, 5),
            (41, 31, 6),
            (50, 32, 6),
        ),
        _pair(
            ("one third interpolation", lambda a, b: (2 * a + b) // 3),
            ("two thirds interpolation", lambda a, b: (a + 2 * b) // 3),
            (144, 693),
            (783, 276),
            (231, 858),
        ),
        _pair(
            ("high base metered fare", lambda km, minutes: 300 + 30 * km + 5 * minutes),
            (
                "high mileage metered fare",
                lambda km, minutes: 225 + 40 * km + 6 * minutes,
            ),
            (9, 16),
            (3, 14),
            (6, 20),
        ),
        _pair(
            ("translational kinetic energy", lambda mass, speed: mass * speed**2 // 2),
            ("linear momentum", lambda mass, speed: mass * speed),
            (62, 13),
            (35, 16),
            (54, 21),
        ),
        _pair(
            (
                "distance above the lower power of two",
                lambda n: n - (1 << (n.bit_length() - 1)),
            ),
            (
                "distance below the upper power of two",
                lambda n: (1 << n.bit_length()) - n,
            ),
            (1512,),
            (3310,),
            (5472,),
        ),
        _pair(
            ("quadrupeds from heads and feet", lambda h, f: f // 2 - h),
            ("bipeds from heads and feet", lambda h, f: 2 * h - f // 2),
            (368, 1020),
            (495, 1570),
            (420, 1350),
        ),
        _pair(
            ("hour hand degrees clockwise from twelve", lambda h, m: 30 * h + m // 2),
            ("minute hand degrees clockwise from twelve", lambda h, m: 6 * m),
            (7, 24),
            (4, 40),
            (6, 46),
        ),
        _pair(
            ("distributions with every bin occupied", lambda n, k: comb(n - 1, k - 1)),
            ("distributions allowing empty bins", lambda n, k: comb(n + k - 1, k - 1)),
            (10, 4),
            (10, 5),
            (11, 4),
        ),
        _pair(
            ("subtractive Roman notation", lambda n: _roman(n, True)),
            ("additive Roman notation", lambda n: _roman(n, False)),
            (49,),
            (34,),
            (59,),
        ),
        _pair(
            ("solid character tile", lambda w, h: _tile(w, h, "#")),
            ("outlined character tile", lambda w, h: _tile(w, h, ".")),
            (3, 3),
            (3, 4),
            (4, 3),
        ),
        _pair(
            ("comparative adjective", lambda word: _degree(word, "er")),
            ("superlative adjective", lambda word: _degree(word, "est")),
            ("tall",),
            ("tidy",),
            ("brave",),
        ),
        _pair(
            (
                "mask even dial digits",
                lambda s: s.translate(str.maketrans("02468", "*****")),
            ),
            (
                "mask odd dial digits",
                lambda s: s.translate(str.maketrans("13579", "*****")),
            ),
            ("35128",),
            ("97406",),
            ("23091",),
        ),
        _pair(
            ("merge counts by summing", lambda key, a, b: {key: a + b}),
            ("merge counts by maximum", lambda key, a, b: {key: max(a, b)}),
            ("tan", 23, 16),
            ("oak", 14, 32),
            ("gem", 55, 27),
        ),
        _pair(
            ("completed units as tally marks", lambda done, total: "X" * done),
            (
                "outstanding units as tally marks",
                lambda done, total: "X" * (total - done),
            ),
            (5, 13),
            (11, 13),
            (6, 15),
        ),
        _pair(
            ("ASCII code points as decimal list", lambda s: [ord(c) for c in s]),
            (
                "alphabet letter scores as decimal list",
                lambda s: [ord(c) - 64 for c in s],
            ),
            ("OWL",),
            ("BAY",),
            ("RIM",),
        ),
        _pair(
            (
                "classify readings below threshold",
                lambda xs, t: [int(x < t) for x in xs],
            ),
            (
                "classify readings above threshold",
                lambda xs, t: [int(x > t) for x in xs],
            ),
            ([-3, 5, 1], 2),
            ([6, 2, 7], 8),
            ([9, 4, 2], 5),
        ),
    )
