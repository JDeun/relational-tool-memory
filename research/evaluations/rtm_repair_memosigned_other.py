"""R7581. Matched-width controls for fresh numerical and structural operations."""

from datetime import date, timedelta

from rtm_repair_memobind_numeric import _pair


def _days(a, b, weekend):
    start = date.fromisoformat(a)
    length = (date.fromisoformat(b) - start).days
    return sum(
        ((start + timedelta(days=n)).weekday() >= 5) == weekend for n in range(length)
    )


def _clock(s, offset):
    hour, minute = s.split(":")
    return f"{(int(hour) + offset) % 24:02}:{minute}"


def _mask(s, repeated):
    return "".join(c if (s.count(c) > 1) == repeated else "." for c in s)


def _resize(w, h, n, side):
    basis = side(w, h)
    return w * n // basis, h * n // basis


def _swatch(r, g, b, delta):
    return "".join(f"{v + delta:02x}" for v in (r, g, b))


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("weekday count in half open dates", lambda a, b: _days(a, b, False)),
            ("weekend count in half open dates", lambda a, b: _days(a, b, True)),
            ("2025-01-06", "2025-03-03"),
            ("2024-07-01", "2024-09-02"),
            ("2023-01-02", "2023-03-13"),
        ),
        _pair(
            ("checker cells matching the corner color", lambda h, w: (h * w + 1) // 2),
            ("checker cells unlike the corner color", lambda h, w: h * w // 2),
            (31, 35),
            (19, 23),
            (27, 29),
        ),
        _pair(
            (
                "incircle tangent from vertex opposite a",
                lambda a, b, c: (b + c - a) // 2,
            ),
            (
                "incircle tangent from vertex opposite b",
                lambda a, b, c: (a + c - b) // 2,
            ),
            (39, 31, 42),
            (39, 51, 54),
            (48, 44, 50),
        ),
        _pair(
            ("thin lens image distance", lambda u, f: u * f // (u - f)),
            ("thin lens object to image distance", lambda u, f: u * u // (u - f)),
            (120, 80),
            (210, 120),
            (144, 96),
        ),
        _pair(
            ("serial two stage processing time", lambda n, a, b: n * (a + b)),
            (
                "pipelined two stage processing time",
                lambda n, a, b: a + b + (n - 1) * max(a, b),
            ),
            (9, 15, 11),
            (12, 8, 13),
            (14, 17, 9),
        ),
        _pair(
            (
                "sum after trimming one observation per tail",
                lambda xs: sum(sorted(xs)[1:-1]),
            ),
            (
                "sum after winsorizing one observation per tail",
                lambda xs: sum(sorted(xs)[1:-1]) + sorted(xs)[1] + sorted(xs)[-2],
            ),
            ([63, 29, 48, 41, 75],),
            ([24, 74, 51, 85, 28],),
            ([57, 83, 62, 34, 49],),
        ),
        _pair(
            (
                "amount of dilute paint for target concentration",
                lambda lo, hi, t, n: n * (hi - t) // (hi - lo),
            ),
            (
                "amount of concentrated paint for target concentration",
                lambda lo, hi, t, n: n * (t - lo) // (hi - lo),
            ),
            (10, 50, 23, 400),
            (20, 70, 52, 600),
            (15, 55, 34, 800),
        ),
        _pair(
            (
                "long rectangle side from perimeter and gap",
                lambda p, d: (p + 2 * d) // 4,
            ),
            (
                "short rectangle side from perimeter and gap",
                lambda p, d: (p - 2 * d) // 4,
            ),
            (140, 8),
            (196, 12),
            (236, 14),
        ),
        _pair(
            ("UTC clock to local wall time", lambda s, h: _clock(s, h)),
            ("local wall time to UTC clock", lambda s, h: _clock(s, -h)),
            ("12:34", 3),
            ("21:40", -5),
            ("01:18", 8),
        ),
        _pair(
            ("map local coordinates to global", lambda x, y, u, v: (x + u, y + v)),
            ("map global coordinates to local", lambda x, y, u, v: (x - u, y - v)),
            (42, 53, 12, 27),
            (64, 32, 21, 16),
            (79, 61, 13, 35),
        ),
        _pair(
            ("mask unrepeated characters with dots", lambda s: _mask(s, True)),
            ("mask recurrent characters with dots", lambda s: _mask(s, False)),
            ("paper",),
            ("cocoa",),
            ("sunny",),
        ),
        _pair(
            ("next even address on block", lambda block, n: f"{block}-{n + 2 - n % 2}"),
            ("next odd address on block", lambda block, n: f"{block}-{n + 1 + n % 2}"),
            ("Oak", 128),
            ("Bay", 319),
            ("Elm", 684),
        ),
        _pair(
            ("fit an image inside square frame", lambda w, h, n: _resize(w, h, n, max)),
            ("cover a square frame with image", lambda w, h, n: _resize(w, h, n, min)),
            (60, 40, 240),
            (45, 75, 300),
            (80, 64, 400),
        ),
        _pair(
            (
                "remaining stock after reservations",
                lambda xs, ys: [x - y for x, y in zip(xs, ys, strict=True)],
            ),
            (
                "stock after returned shipments",
                lambda xs, ys: [x + y for x, y in zip(xs, ys, strict=True)],
            ),
            ([24, 48, 63], [7, 5, 4]),
            ([32, 27, 44], [6, 8, 2]),
            ([81, 73, 47], [9, 4, 3]),
        ),
        _pair(
            (
                "shift RGB down to black endpoint",
                lambda r, g, b: _swatch(r, g, b, -min(r, g, b)),
            ),
            (
                "shift RGB up to white endpoint",
                lambda r, g, b: _swatch(r, g, b, 255 - max(r, g, b)),
            ),
            (80, 32, 48),
            (33, 97, 81),
            (119, 87, 135),
        ),
        _pair(
            (
                "package with lower ticket price",
                lambda a, b, x, u, y, v: a if x < y else b,
            ),
            (
                "package with lower unit price",
                lambda a, b, x, u, y, v: a if x * v < y * u else b,
            ),
            ("Ar", "Xi", 8, 3, 12, 6),
            ("Fa", "Up", 15, 5, 7, 2),
            ("Lo", "Za", 9, 4, 14, 8),
        ),
    )
