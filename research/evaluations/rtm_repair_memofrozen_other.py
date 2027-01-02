"""R7521. Fresh numerical and non-positional transformation contrasts."""

from datetime import date, timedelta
from math import comb

from rtm_repair_memobind_numeric import _pair

_KEYS = {
    c: str(k)
    for k, letters in enumerate(
        ("abc", "def", "ghi", "jkl", "mno", "pqrs", "tuv", "wxyz"), 2
    )
    for c in letters
}
_MORSE = {
    "a": ".-",
    "c": "-.-.",
    "d": "-..",
    "g": "--.",
    "n": "-.",
    "o": "---",
    "s": "...",
    "t": "-",
    "u": "..-",
}
_WINDS = {
    "NE": "northeast",
    "SW": "southwest",
    "W": "west",
    "E": "east",
    "SE": "southeast",
    "NW": "northwest",
}
_NOTES = ("C", "Db", "D", "Eb", "E", "F", "Gb", "G", "Ab", "A", "Bb", "B")


def _slope(x, y, u, v):
    return (v - y) // (u - x)


def _triad(root, third):
    pitch = _NOTES.index(root)
    return " ".join(_NOTES[(pitch + step) % 12] for step in (0, third, 7))


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("grid graph vertices", lambda h, w: h * w),
            ("grid graph undirected edges", lambda h, w: h * (w - 1) + w * (h - 1)),
            (13, 17),
            (18, 14),
            (12, 19),
        ),
        _pair(
            ("distance apart after opposite travel", lambda a, b, t: (a + b) * t),
            ("distance apart after parallel travel", lambda a, b, t: abs(a - b) * t),
            (47, 18, 4),
            (31, 12, 6),
            (69, 24, 3),
        ),
        _pair(
            ("integer line slope through two points", _slope),
            (
                "vertical intercept of integer slope line",
                lambda x, y, u, v: y - x * _slope(x, y, u, v),
            ),
            (1, 36, 3, 78),
            (3, -22, 7, -58),
            (-3, 29, 0, -13),
        ),
        _pair(
            ("parallel resistance in whole ohms", lambda a, b: a * b // (a + b)),
            ("series resistance in ohms", lambda a, b: a + b),
            (12, 60),
            (60, 90),
            (96, 32),
        ),
        _pair(
            ("same color pairs from two bins", lambda a, b: comb(a, 2) + comb(b, 2)),
            ("mixed color pairs from two bins", lambda a, b: a * b),
            (27, 4),
            (16, 15),
            (13, 19),
        ),
        _pair(
            ("nearest tick on a regular scale", lambda x, w: (x + w // 2) // w * w),
            ("center of containing scale interval", lambda x, w: x // w * w + w // 2),
            (87, 20),
            (141, 12),
            (335, 14),
        ),
        _pair(
            ("cartons needed to pack all pieces", lambda n, c: -(-n // c)),
            ("unused spaces after packing", lambda n, c: -n % c),
            (399, 16),
            (967, 28),
            (769, 24),
        ),
        _pair(
            ("baseball total bases", lambda a, b, c, d: a + 2 * b + 3 * c + 4 * d),
            ("baseball hits across four categories", lambda a, b, c, d: a + b + c + d),
            (18, 6, 2, 3),
            (20, 9, 1, 7),
            (25, 7, 3, 5),
        ),
        _pair(
            ("RGB intensities from color code", lambda s: tuple(bytes.fromhex(s))),
            (
                "CMY intensities from color code",
                lambda s: tuple(255 - v for v in bytes.fromhex(s)),
            ),
            ("0033aa",),
            ("ff8822",),
            ("6699cc",),
        ),
        _pair(
            ("telephone keypad spelling", lambda word: "".join(_KEYS[c] for c in word)),
            (
                "Morse spelling with letter gaps",
                lambda word: " ".join(_MORSE[c] for c in word),
            ),
            ("cat",),
            ("dog",),
            ("sun",),
        ),
        _pair(
            ("wind origin from compass abbreviation", lambda s: _WINDS[s]),
            (
                "wind destination from compass abbreviation",
                lambda s: _WINDS[s.translate(str.maketrans("NSEW", "SNWE"))],
            ),
            ("NE",),
            ("W",),
            ("SE",),
        ),
        _pair(
            ("text field assignment", lambda field, value: {field: value}),
            ("integer field assignment", lambda field, value: {field: int(value)}),
            ("box", "07"),
            ("age", "24"),
            ("lot", "036"),
        ),
        _pair(
            (
                "net displacement of compass steps",
                lambda s: (s.count("E") - s.count("W"), s.count("N") - s.count("S")),
            ),
            (
                "total horizontal and vertical travel",
                lambda s: (s.count("E") + s.count("W"), s.count("N") + s.count("S")),
            ),
            ("EWNNN",),
            ("WSEWWN",),
            ("SSEN",),
        ),
        _pair(
            (
                "calendar date after a day offset",
                lambda s, n: (date.fromisoformat(s) + timedelta(days=n)).isoformat(),
            ),
            (
                "calendar date before a day offset",
                lambda s, n: (date.fromisoformat(s) - timedelta(days=n)).isoformat(),
            ),
            ("2020-03-01", 3),
            ("2021-12-28", 7),
            ("2023-05-04", 9),
        ),
        _pair(
            (
                "playing card rank name",
                lambda rank, suit: {"J": "jack", "K": "king", "A": "ace"}[rank],
            ),
            (
                "playing card suit name",
                lambda rank, suit: {"D": "diamonds", "H": "hearts", "S": "spades"}[
                    suit
                ],
            ),
            ("J", "D"),
            ("K", "H"),
            ("A", "S"),
        ),
        _pair(
            ("major triad notes", lambda root: _triad(root, 4)),
            ("minor triad notes", lambda root: _triad(root, 3)),
            ("C",),
            ("F",),
            ("G",),
        ),
    )
