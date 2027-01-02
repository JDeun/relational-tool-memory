"""R7641. Eight families of independent paired string tools."""

from collections import deque
from functools import partial


def _seam(i, j, text):
    k = text.index("|")
    return text[k + i] + text[k + j]


def _ends(flag, text, instructions):
    q = deque(text)
    return "".join(q.popleft() if bit == flag else q.pop() for bit in instructions)


def _lanes(first, text, tags):
    queues = [
        "".join(c for c, t in zip(text, tags, strict=True) if t == lane)
        for lane in first
    ]
    return "".join(a + b for a, b in zip(*queues, strict=True))


def _remove(back, text, indices):
    q = list(text)
    for k in map(int, indices):
        q.pop(-1 - k if back else k)
    return "".join(q)


def _flush(flag, text, codes):
    stack = []
    out = []
    for letter, bit in zip(text, codes, strict=True):
        stack.append(letter)
        if bit == flag:
            out.extend(reversed(stack))
            stack.clear()
    return "".join(out + stack[::-1])


def _path(i, j, text):
    fields = text.split("/")
    return fields[i] + "/" + fields[j]


def _tokens(reverse, text):
    tokens = [text[i : i + 2] for i in range(0, len(text), 2)]
    return "".join(sorted(tokens, key=lambda t: t[1], reverse=reverse))


def _distance(far, text, origin):
    return "".join(sorted(text, key=lambda c: abs(ord(c) - ord(origin)), reverse=far))


def _pairs(spread, text):
    def rank(pair):
        a, b = map(ord, pair)
        return abs(a - b) if spread else a + b

    return "".join(sorted([text[i : i + 2] for i in range(0, len(text), 2)], key=rank))


def _mirror(reverse, text):
    out = list(text)
    for i in range(len(text) // 2):
        j = -1 - i
        out[i], out[j] = sorted((text[i], text[j]), reverse=reverse)
    return "".join(out)


def _triangle(order, a, b, c):
    row = a + b + c
    return "".join(row[i] for i in order)


def factory() -> tuple:
    """Each row declares two callables followed by four unexecuted argument tuples."""
    rows = []

    def add(name, ops, *inputs):
        rows.append((name, ops, *((x,) if isinstance(x, str) else x for x in inputs)))

    def paired(name, fn, left, right, *inputs):
        add(name, (partial(fn, left), partial(fn, right)), *inputs)

    # Offsets relative to the separator.
    def seam(name, left, right, *inputs):
        add(name, (partial(_seam, *left), partial(_seam, *right)), *inputs)

    seam(
        "inner two seam depths",
        (-1, 1),
        (-2, 2),
        "lamp|roof",
        "wave|sand",
        "kite|wind",
        "wood|palm",
    )
    seam(
        "outer two seam depths",
        (-3, 3),
        (-4, 4),
        "bear|claw",
        "boat|sail",
        "song|bird",
        "park|gate",
    )
    seam(
        "mixed seam depths",
        (-1, 3),
        (-3, 1),
        "moon|beam",
        "lake|fish",
        "pens|desk",
        "snow|sled",
    )
    seam(
        "alternating seam flanks",
        (-1, -3),
        (1, 3),
        "lion|mane",
        "yarn|wool",
        "dark|blue",
        "pear|tree",
    )

    # Queues and command streams.
    paired(
        "deque removals by command",
        _ends,
        "0",
        "1",
        ("grape", "00101"),
        ("brick", "01100"),
        ("flame", "11010"),
        ("cloud", "01011"),
    )
    paired(
        "alternate two tagged lanes",
        _lanes,
        "01",
        "10",
        ("planet", "001011"),
        ("garden", "100110"),
        ("winter", "011001"),
        ("carpet", "110100"),
    )
    paired(
        "remove queue offsets from either end",
        _remove,
        False,
        True,
        ("tundra", "1021"),
        ("spring", "2110"),
        ("magnet", "1201"),
        ("rocket", "0122"),
    )
    paired(
        "flush a letter stack on a command",
        _flush,
        "1",
        "0",
        ("silver", "100101"),
        ("copper", "011010"),
        ("basket", "110010"),
        ("hammer", "010011"),
    )

    # Three-component paths.
    add(
        "reverse neighboring path components",
        (partial(_path, 1, 0), partial(_path, 2, 1)),
        "ax/by/cz",
        "ui/db/os",
        "in/to/up",
        "qa/it/hr",
    )
    add(
        "connect path endpoints",
        (partial(_path, 0, 2), partial(_path, 2, 0)),
        "en/us/ca",
        "de/at/ch",
        "sv/no/fi",
        "ko/jp/cn",
    )
    add(
        "path extension from child components",
        (lambda s: s[:2] + "." + s[3] + s[6], lambda s: s[:2] + "." + s[4] + s[7]),
        "ab/cd/ef",
        "go/py/js",
        "eu/be/nl",
        "la/ny/sf",
    )
    add(
        "abbreviate two path components",
        (lambda s: s[0] + "/" + s[3] + s[5:], lambda s: s[:4] + "/" + s[6]),
        "ri/ve/rs",
        "so/ck/et",
        "ba/ll/et",
        "an/ch/or",
    )

    # Three operands and two binary operators.
    add(
        "prefix expression by association",
        (lambda s: s[3] + s[1] + s[::2], lambda s: s[1] + s[0] + s[3] + s[2] + s[4]),
        "x+y*z",
        "a-b/c",
        "p*q+r",
        "j/k-l",
    )
    add(
        "postfix expression by association",
        (lambda s: s[0] + s[2] + s[1] + s[4] + s[3], lambda s: s[::2] + s[3] + s[1]),
        "g+h/i",
        "d-e*f",
        "u*v+w",
        "s/t-r",
    )
    add(
        "explicit binary expression grouping",
        (lambda s: "(" + s[:3] + ")" + s[3:], lambda s: s[:2] + "(" + s[2:] + ")"),
        "b*c-d",
        "n+q/r",
        "i-l+m",
        "e/f*g",
    )
    add(
        "notation for left associated expression",
        (lambda s: s[3] + s[1] + s[::2], lambda s: s[0] + s[2] + s[1] + s[4] + s[3]),
        "a+d*k",
        "z-m/g",
        "v*w-s",
        "o/p+q",
    )

    # Compact name and label rendering.
    add(
        "two dot clipping",
        (lambda s, n: s[:n] + "..", lambda s, n: ".." + s[-n:]),
        ("olive", 2),
        ("cedar", 2),
        ("maple", 2),
        ("birch", 2),
    )
    add(
        "place initials beside family name",
        (lambda a, b, c: a[0] + b[0] + "-" + c, lambda a, b, c: c + "-" + a[0] + b[0]),
        ("amy", "joy", "bell"),
        ("bob", "tim", "ross"),
        ("kim", "lee", "park"),
        ("joe", "ray", "ford"),
    )
    add(
        "contract one side of an underscored label",
        (lambda s: s[:2] + s[3:], lambda s: s[:-1]),
        "red_fox",
        "hot_pot",
        "dog_bed",
        "big_sky",
    )
    add(
        "mask one side of a compound code",
        (lambda s: "***" + s[3:], lambda s: s[:4] + "***"),
        "abc:uvw",
        "def:xyz",
        "ghi:qrs",
        "jkl:nop",
    )

    # Reordering and sorting.
    paired(
        "tag priority by attached digit",
        _tokens,
        False,
        True,
        "d3a1c2",
        "p2r3x1",
        "t4n2b7",
        "g9j1y3",
    )
    paired(
        "letters by distance from pivot",
        _distance,
        False,
        True,
        ("rbma", "i"),
        ("pine", "j"),
        ("boat", "d"),
        ("desk", "q"),
    )
    paired(
        "rank digraphs by sum or spread",
        _pairs,
        False,
        True,
        "lzbody",
        "cqjrmn",
        "ezfulv",
        "ayfkpo",
    )
    paired(
        "sort opposing letter pairs",
        _mirror,
        False,
        True,
        "mugrat",
        "patnry",
        "fodler",
        "circus",
    )

    # Triangle with one, two and three letters in its rows.
    paired(
        "triangular left or right edge",
        _triangle,
        (0, 1, 3),
        (0, 2, 5),
        ("t", "ur", "tle"),
        ("c", "ar", "rot"),
        ("b", "ut", "ton"),
        ("r", "ab", "bit"),
    )
    paired(
        "triangular row scan from either end",
        _triangle,
        (0, 1, 2, 3, 4, 5),
        (3, 4, 5, 1, 2, 0),
        ("h", "oc", "key"),
        ("s", "al", "mon"),
        ("d", "ra", "gon"),
        ("k", "it", "ten"),
    )
    paired(
        "triangular perimeter from apex",
        _triangle,
        (0, 2, 5, 4, 3, 1),
        (0, 1, 3, 4, 5, 2),
        ("f", "lo", "wer"),
        ("s", "il", "ver"),
        ("b", "ro", "nze"),
        ("m", "ar", "ble"),
    )
    paired(
        "triangular diagonal traversal",
        _triangle,
        (0, 1, 3, 2, 4, 5),
        (0, 2, 5, 1, 4, 3),
        ("p", "la", "net"),
        ("w", "in", "ter"),
        ("b", "uc", "ket"),
        ("p", "ic", "kle"),
    )

    # Delimited spans.
    add(
        "unwrap one nesting level",
        (
            lambda s: s.replace("(", "").replace(")", ""),
            lambda s: s.replace("[", "").replace("]", ""),
        ),
        "a[b(c)d]e",
        "f[g(h)i]j",
        "k[l(m)n]o",
        "p[q(r)s]t",
    )
    add(
        "exchange marked spans or unmarked ends",
        (
            lambda s: s[:2] + s[7:9] + s[4:7] + s[2:4] + s[9:],
            lambda s: s[-1] + s[1:-1] + s[0],
        ),
        "a[bc]d[ef]g",
        "h[ij]k[lm]n",
        "o[pq]r[st]u",
        "v[wx]y[za]b",
    )
    add(
        "double inner or outer tag",
        (lambda s: s[:4] + s[4:7] * 2 + ">", lambda s: s[:3] + s),
        "bee<cat>",
        "ant<bug>",
        "kit<fox>",
        "cow<hen>",
    )
    add(
        "relocate braces to adjacent field",
        (
            lambda s: "{" + s[:2] + "}" + s[3:5] + s[6:],
            lambda s: s[:2] + s[3:5] + "{" + s[6:] + "}",
        ),
        "ab{cd}ef",
        "gh{ij}kl",
        "mn{op}qr",
        "st{uv}wx",
    )
    return tuple(rows)
