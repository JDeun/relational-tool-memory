"""R7623. Four families of paired position, text, and sequence rules."""

from functools import partial
from itertools import pairwise
from operator import gt, lt


def _cells(indices, board):
    return "".join(board[i] for i in indices)


def _columns(choose, left, right):
    return "".join(choose(a, b) for a, b in zip(left, right, strict=True))


def _different(a, b):
    return "".join(x for x, y in zip(a, b, strict=True) if x != y)


def _mask(s, offset):
    out = list(s)
    for i, (a, b) in enumerate(pairwise(s)):
        if a == b:
            out[i + offset] = "."
    return "".join(out)


def _capitalize(s, offset):
    def mark(w):
        out = list(w)
        out[offset] = out[offset].upper()
        return "".join(out)

    return "-".join(map(mark, s.split("-")))


def _steps(test, s):
    return "".join("1" if test(a, b) else "0" for a, b in pairwise(s))


def _rotation(choose, s):
    return choose(s[i:] + s[:i] for i in range(len(s)))


def _merge(before, left, right):
    # Every cross-stream head comparison is strict in these examples.
    result = ""
    while left and right:
        if before(left[0], right[0]):
            result += left[0]
            left = left[1:]
        else:
            result += right[0]
            right = right[1:]
    return result + left + right


def _zigzag(s, high):
    letters = sorted(s, reverse=True)
    n = len(s) // 2
    halves = letters[:n], letters[n:]
    if not high:
        halves = halves[::-1]
    return "".join(a + b for a, b in zip(*halves, strict=True))


def _fields(s, column):
    return "/".join(sorted(s.split("/"), key=lambda w: w[column]))


def factory() -> tuple:
    """Each side has an independent past and a new input. Evaluation is deferred."""
    rows = []

    def single(name, functions, *inputs):
        rows.append((name, functions, *((s,) for s in inputs)))

    # Four by four boards with fixed, ordered paths through the cells.
    def shape(name, left, right, *inputs):
        single(name, (partial(_cells, left), partial(_cells, right)), *inputs)

    shape(
        "grid corners or central square",
        (0, 3, 12, 15),
        (5, 6, 9, 10),
        "sandpinewolfbird",
        "treelakefrogduck",
        "roadwindpathrain",
        "fishpondboatreed",
    )
    shape(
        "left or right boot outline",
        (0, 4, 8, 9),
        (3, 7, 11, 10),
        "plumpearfigsdate",
        "barkleafstembuds",
        "snowicedriftmile",
        "lionswanoxenorca",
    )
    shape(
        "S or Z tetromino sample",
        (1, 2, 4, 5),
        (0, 1, 5, 6),
        "cafetealmintcake",
        "silkwoolsuitbelt",
        "dawnglowduskstar",
        "deskworkpagefont",
    )
    shape(
        "inverted or upright T sample",
        (6, 9, 10, 11),
        (0, 1, 2, 5),
        "bearcubslairwood",
        "towndockbaysship",
        "greybirdnesteggs",
        "firecoalsmokebox",
    )

    # Two fields with aligned characters or a shared alphabet.
    rows.extend(
        (
            (
                "outside or inside of both fields",
                (
                    lambda x, y: x[0] + x[-1] + y[0] + y[-1],
                    lambda x, y: x[1:-1] + y[1:-1],
                ),
                ("leaf", "buds"),
                ("frog", "toad"),
                ("gate", "path"),
                ("drum", "beat"),
            ),
            (
                "alphabetically earlier or later at each column",
                (partial(_columns, min), partial(_columns, max)),
                ("tulip", "raven"),
                ("cabin", "beach"),
                ("maple", "cedar"),
                ("grape", "melon"),
            ),
            (
                "shared alphabet in left or right order",
                (
                    lambda x, y: "".join(c for c in x if c in y),
                    lambda x, y: "".join(c for c in y if c in x),
                ),
                ("stone", "other"),
                ("flask", "sofar"),
                ("brick", "chair"),
                ("fruit", "rifle"),
            ),
            (
                "differing letters from left or right field",
                (_different, lambda x, y: _different(y, x)),
                ("blend", "bless"),
                ("flame", "flash"),
                ("grace", "graph"),
                ("thorn", "those"),
            ),
        )
    )

    # Local formatting and adjacent comparisons.
    single(
        "mark second or first letter of adjacent duplicates",
        (lambda s: _mask(s, 1), lambda s: _mask(s, 0)),
        "coffee",
        "refill",
        "oodles",
        "across",
    )
    single(
        "capitalize start or end of hyphenated parts",
        (lambda s: _capitalize(s, 0), lambda s: _capitalize(s, -1)),
        "dog-run",
        "key-pad",
        "sun-hat",
        "bus-top",
    )
    single(
        "bracketed code before or after digits",
        (lambda s: f"[{s[:2]}]{s[2:]}", lambda s: f"{s[2:]}[{s[:2]}]"),
        "SR9624",
        "PL6317",
        "WA2439",
        "XB1503",
    )
    single(
        "binary mask of increases or decreases",
        (partial(_steps, lt), partial(_steps, gt)),
        "0132546",
        "1024635",
        "1503642",
        "2013465",
    )

    # Reorder characters while keeping the same multiset.
    single(
        "minimum or maximum cyclic spelling",
        (partial(_rotation, min), partial(_rotation, max)),
        "mural",
        "blaze",
        "opera",
        "coral",
    )
    rows.append(
        (
            "merge by earlier or later queue head",
            (partial(_merge, lt), partial(_merge, gt)),
            ("mug", "tea"),
            ("hen", "fox"),
            ("map", "fog"),
            ("sky", "pot"),
        )
    )
    single(
        "wiggle sort starting low or high",
        (lambda s: _zigzag(s, False), lambda s: _zigzag(s, True)),
        "marble",
        "zephyr",
        "quartz",
        "glider",
    )
    single(
        "collate paired tags by first or second field",
        (lambda s: _fields(s, 0), lambda s: _fields(s, 1)),
        "xz/by/ma",
        "kx/jf/bm",
        "td/wb/fz",
        "ep/lb/ic",
    )
    return tuple(rows)
