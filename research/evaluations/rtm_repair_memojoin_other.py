"""R7623. New pairs of independent tool calls with matched output widths."""

import string


def _grid_squares(shape):
    w, h = shape
    return sum((w - k + 1) * (h - k + 1) for k in range(1, min(w, h) + 1))


def _grid_oblongs(shape):
    w, h = shape
    return (w * (w + 1) * h * (h + 1)) // 4 - _grid_squares(shape)


def _areas():
    # Both elliptic and circular areas are expressed in units of pi.
    return (
        (
            "box lateral wrap versus two end covers",
            (lambda w, h, d: 2 * (w + h) * d, lambda w, h, d: 2 * w * h),
            (13, 12, 5),
            (16, 9, 7),
            (8, 13, 6),
            (18, 9, 4),
        ),
        (
            "ellipse area coefficient versus squared focal radius",
            (lambda a, b: a * b, lambda a, b: a * a - b * b),
            (26, 16),
            (21, 15),
            (28, 17),
            (25, 19),
        ),
        (
            "square versus nonsquare subrectangles",
            (_grid_squares, _grid_oblongs),
            ((6, 7),),
            ((7, 7),),
            ((6, 8),),
            ((7, 8),),
        ),
        (
            "swept versus unswept area coefficient",
            (
                lambda r, deg: r * r * deg // 360,
                lambda r, deg: r * r * (360 - deg) // 360,
            ),
            (20, 135),
            (24, 225),
            (30, 120),
            (28, 270),
        ),
    )


def _vectors():
    return (
        (
            "unsigned word in big versus little endian bytes",
            (lambda n: divmod(n, 256), lambda n: divmod(n, 256)[::-1]),
            (3117,),
            (16155,),
            (9267,),
            (18960,),
        ),
        (
            "warehouse transfer outbound versus inbound",
            (lambda a, b, q: (a - q, b + q), lambda a, b, q: (a + q, b - q)),
            (43, 67, 8),
            (58, 31, 11),
            (77, 25, 9),
            (29, 86, 5),
        ),
        (
            "three sample erosion versus dilation",
            (lambda x: (min(x[:3]), min(x[1:])), lambda x: (max(x[:3]), max(x[1:]))),
            ([21, 32, 49, 53],),
            ([72, 29, 54, 14],),
            ([83, 48, 16, 57],),
            ([36, 17, 52, 88],),
        ),
        (
            "absolute residuals around mean versus median",
            (
                lambda x: tuple(abs(t - sum(x) // 3) for t in x),
                lambda x: tuple(abs(t - sorted(x)[1]) for t in x),
            ),
            ([1, 2, 9],),
            ([7, 3, 2],),
            ([2, 7, 9],),
            ([8, 1, 3],),
        ),
    )


def _formats():
    return (
        (
            "time label to minutes versus last minute and seconds",
            (lambda h, m, s: f"{h:02}:{m:02}", lambda h, m, s: f"{m:02}:{s:02}"),
            (13, 17, 54),
            (16, 27, 45),
            (19, 33, 22),
            (21, 41, 36),
        ),
        (
            "XML empty element versus closing tag",
            (lambda tag: f"<{tag}/>", lambda tag: f"</{tag}>"),
            ("leaf",),
            ("path",),
            ("node",),
            ("line",),
        ),
        (
            "account as user at site versus site slash user",
            (lambda user, site: f"{user}@{site}", lambda user, site: f"{site}/{user}"),
            ("ana", "uw"),
            ("jim", "ny"),
            ("rae", "sf"),
            ("ken", "la"),
        ),
        (
            "progress label complete versus outstanding",
            (
                lambda done, total: f"{100 * done // total}%",
                lambda done, total: f"{100 * (total - done) // total}%",
            ),
            (15, 20),
            (27, 90),
            (42, 75),
            (26, 65),
        ),
    )


def _shift(alphabet, step):
    new = alphabet[step:] + alphabet[:step]
    return str.maketrans(alphabet, new)


def _edits():
    vowels = "aeiou"
    keyboard = "qwertyuiop"
    return (
        (
            "next versus previous vowel in a cycle",
            (
                lambda w: w.translate(_shift(vowels, 1)),
                lambda w: w.translate(_shift(vowels, -1)),
            ),
            ("aerie",),
            ("ideal",),
            ("easel",),
            ("audio",),
        ),
        (
            "mark before versus after each a",
            (lambda w: w.replace("a", "*a"), lambda w: w.replace("a", "a*")),
            ("amber",),
            ("piano",),
            ("trial",),
            ("tonal",),
        ),
        (
            "mask separators versus punctuation",
            (
                lambda w: "".join("*" if c.isspace() else c for c in w),
                lambda w: "".join("*" if c in string.punctuation else c for c in w),
            ),
            ("hot red-ink",),
            ("dog-ear tag",),
            ("sky lab.net",),
            ("cap:toy car",),
        ),
        (
            "right versus left neighbor on the upper letter row",
            (
                lambda w: w.translate(_shift(keyboard, 1)),
                lambda w: w.translate(_shift(keyboard, -1)),
            ),
            ("tree",),
            ("yurt",),
            ("wire",),
            ("riot",),
        ),
    )


def factory() -> tuple:
    """Return two callables and four inputs per task, without evaluating them."""
    return _areas() + _vectors() + _formats() + _edits()
