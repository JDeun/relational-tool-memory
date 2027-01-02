"""R7656. Eight families of paired tasks over positions, symbols and sequences."""

from functools import partial


def _near(text, offset, match):
    return "".join(text[i + offset] for i, c in enumerate(text) if match(c))


def _marks(text, offset):
    return _near(text, offset, lambda c: not c.isalpha())


def _punctuation(text, offset):
    indices = sorted(range(1, len(text), 2), key=lambda i: text[i + offset])
    return "".join(text[i] for i in indices)


def _station(step, text, here):
    stops = [text[i : i + 2] for i in range(0, len(text), 2)]
    return stops[(stops.index(here) + step) % len(stops)]


def _tracks(before, a, b, signals):
    line = 0
    result = []
    for i, c in enumerate(signals):
        if before and c == "!":
            line = 1 - line
        result.append((a, b)[line][i])
        if not before and c == "!":
            line = 1 - line
    return "".join(result)


def _schedule(direction, text, now):
    times = zip(text[::2], map(int, text[1::2]), strict=True)
    ordered = sorted(times, key=lambda x: direction * (x[1] - now) % 10)
    return "".join(label for label, _ in ordered[:2])


def _case(source, target):
    return "".join(
        y.upper() if x.isupper() else y.lower()
        for x, y in zip(source, target, strict=True)
    )


def _cycle(text, upper):
    chars = list(text)
    indices = [i for i, c in enumerate(text) if c.isupper() == upper]
    for i, j in zip(indices, indices[1:] + indices[:1], strict=True):
        chars[i] = text[j]
    return "".join(chars)


def _rotate_axis(s, r, c, by_row):
    board = list(s)
    block = slice(r * 3, 3 * r + 3) if by_row else slice(c, None, 3)
    values = board[block]
    board[block] = values[1:] + values[:1]
    return "".join(board)


def _samples(s, ids, by_row):
    return "".join(s[i if by_row else (i % 2) * 3 + i // 2] for i in map(int, ids))


def _vowels(s):
    return [i for i, c in enumerate(s) if c in "aeiou"]


def _break(s, first):
    i = _vowels(s)[0] + 1 if first else _vowels(s)[-1]
    return s[:i] + "|" + s[i:]


def _cover(inside, s, mask):
    idx = _vowels(s)
    return "".join(
        mask if (idx[0] <= i <= idx[-1]) == inside else c for i, c in enumerate(s)
    )


def _circle(step, s, c):
    return "".join(s[(s.index(c) + j * step) % len(s)] for j in range(3))


def _omit(step, s, c):
    i = s.index(c)
    return "".join(t for j, t in enumerate(s) if j not in (i, (i + step) % len(s)))


def _skip(parity, s, c):
    i = s.index(c)
    return (s[i + 1 :] + s[:i])[parity::2]


def _expand(reverse, s):
    lengths = s[1::2]
    if reverse:
        lengths = lengths[::-1]
    return "".join(c * int(k) for c, k in zip(s[::2], lengths, strict=True))


def _rest(s, request):
    return "".join(c for c in s if c not in request)


def _remove(s, first):
    a, b = s.split()
    left = "".join(c for c in a if c not in b) if first else a
    right = b if first else "".join(c for c in b if c not in a)
    return left + " " + right


def _highlight(match, s, key):
    return " ".join(w.upper() if w.startswith(key) == match else w for w in s.split())


def factory() -> tuple:
    """Each set of four tasks uses a common family of operations."""
    rows = []

    def add(name, pair, *inputs):
        rows.append((name, pair, *((s,) if isinstance(s, str) else s for s in inputs)))

    # Punctuation and adjacent fields.
    add(
        "neighbors of punctuation marks",
        (lambda s: _marks(s, -1), lambda s: _marks(s, 1)),
        "rm@ay#ce$to",
        "kr/fo+si@md",
        "gh$ja%bu!vi",
        "cy%ne+ps/lo",
    )
    add(
        "rank punctuation by adjacent letter",
        (lambda s: _punctuation(s, -1), lambda s: _punctuation(s, 1)),
        "b#d@a!c",
        "g*m+t?b",
        "p~n:r=k",
        "y%s!a+w",
    )
    add(
        "two character edges of binary clauses",
        (
            lambda s: "".join(t[:2] for t in s.split()),
            lambda s: "".join(t[-2:] for t in s.split()),
        ),
        "u:q n@t s*w",
        "f-g x=m k/v",
        "h?p n%b v!r",
        "d~k r+f w:c",
    )
    add(
        "invert comparisons or exchange extreme operands",
        (
            lambda s: s.translate(str.maketrans("<>", "><")),
            lambda s: s[-1] + s[1:4] + s[0],
        ),
        "p<m>q",
        "b>z<c",
        "r>v>k",
        "d<f<h",
    )

    # Circular and switching routes.
    add(
        "station next to a named stop",
        (partial(_station, 1), partial(_station, -1)),
        ("cdlqwzry", "lq"),
        ("mkrgupbf", "bf"),
        ("jshndvpt", "js"),
        ("azcxlony", "lo"),
    )
    add(
        "switch track before or after signal",
        (partial(_tracks, True), partial(_tracks, False)),
        ("ruby", "wind", "!..!"),
        ("taco", "plum", ".!.!"),
        ("seat", "clay", "!!!."),
        ("jump", "boat", "..!!"),
    )
    add(
        "switch tracks at a specified cut",
        (lambda a, b, k: a[:k] + b[k:], lambda a, b, k: b[:k] + a[k:]),
        ("lamb", "seed", 2),
        ("dawn", "kite", 1),
        ("rock", "fuel", 3),
        ("aqua", "pink", 2),
    )
    add(
        "two nearest stops in cyclic schedule",
        (partial(_schedule, 1), partial(_schedule, -1)),
        ("a8b2c4d6", 5),
        ("p3w0m7x9", 8),
        ("f1k5s7y0", 4),
        ("t4h6c3b8", 1),
    )

    # Case-sensitive parsing and transformations.
    add(
        "letters next to capitals",
        (lambda s: _near(s, -1, str.isupper), lambda s: _near(s, 1, str.isupper)),
        "beTuZaLo",
        "xBytAqGz",
        "sOkDaFne",
        "riFoNaGe",
    )
    add(
        "move uppercase marks one place cyclically",
        (lambda s: _case(s[-1] + s[:-1], s), lambda s: _case(s[1:] + s[0], s)),
        "cAbiN",
        "PaThs",
        "shoRE",
        "TrUck",
    )
    add(
        "transfer capitalization across fields",
        (_case, lambda x, y: _case(y, x)),
        ("SuN", "moP"),
        ("lEg", "TaP"),
        ("RUN", "aXe"),
        ("CaT", "dog"),
    )
    add(
        "cycle one letter case within its positions",
        (lambda s: _cycle(s, True), lambda s: _cycle(s, False)),
        "rAyeN",
        "KlimB",
        "fuNeL",
        "WoRlD",
    )

    # Letter boards and coordinate reads.
    add(
        "swap the two center columns across rows",
        (lambda a, b: a[0] + b[1:3] + a[3], lambda a, b: b[0] + a[1:3] + b[3]),
        ("wood", "fern"),
        ("pale", "dusk"),
        ("line", "cage"),
        ("cart", "oven"),
    )
    add(
        "cross opposite corners from either row",
        (
            lambda a, b: a[0] + b[3] + b[0] + a[3],
            lambda a, b: b[0] + a[3] + a[0] + b[3],
        ),
        ("grip", "mask"),
        ("view", "card"),
        ("fish", "pond"),
        ("blue", "cold"),
    )
    add(
        "advance selected row or column",
        (
            lambda s, r, c: _rotate_axis(s, r, c, True),
            lambda s, r, c: _rotate_axis(s, r, c, False),
        ),
        ("stoneware", 1, 0),
        ("batteries", 0, 2),
        ("paintwork", 2, 1),
        ("songbirds", 0, 0),
    )
    add(
        "read named offsets from rectangular memory",
        (lambda s, t: _samples(s, t, True), lambda s, t: _samples(s, t, False)),
        ("quiver", "024"),
        ("sample", "531"),
        ("border", "132"),
        ("sailor", "405"),
    )

    # Vowel positions.
    add(
        "break inside the outermost vowel pair",
        (lambda s: _break(s, True), lambda s: _break(s, False)),
        "grace",
        "tidal",
        "quiet",
        "cabin",
    )
    add(
        "replace vowels from circular neighbors",
        (
            lambda s: "".join(s[i - 1] if c in "aeiou" else c for i, c in enumerate(s)),
            lambda s: "".join(
                s[(i + 1) % len(s)] if c in "aeiou" else c for i, c in enumerate(s)
            ),
        ),
        "rivet",
        "tango",
        "music",
        "pivot",
    )
    add(
        "concatenate vowel centered bigrams",
        (
            lambda s: "".join(s[i - 1 : i + 1] for i in _vowels(s)),
            lambda s: "".join(s[i : i + 2] for i in _vowels(s)),
        ),
        "braver",
        "flavor",
        "closet",
        "thread",
    )
    add(
        "shade a vowel envelope or its complement",
        (partial(_cover, True), partial(_cover, False)),
        ("bison", "*"),
        ("trade", "#"),
        ("plane", "~"),
        ("adorn", "_"),
    )

    # Named boundaries and circular ranges.
    add(
        "half open range between named points",
        (
            lambda s, a, b: s[s.index(a) : s.index(b)],
            lambda s, a, b: s[s.index(a) + 1 : s.index(b) + 1],
        ),
        ("ticket", "i", "e"),
        ("planet", "l", "e"),
        ("quartz", "a", "z"),
        ("switch", "s", "t"),
    )
    add(
        "sample a labeled circle in steps of two",
        (partial(_circle, 2), partial(_circle, -2)),
        ("frosted", "o"),
        ("beacons", "s"),
        ("vintage", "a"),
        ("parking", "a"),
    )
    add(
        "omit a marker and one circular neighbor",
        (partial(_omit, -1), partial(_omit, 1)),
        ("mosaic", "s"),
        ("legend", "n"),
        ("bridge", "r"),
        ("puzzle", "e"),
    )
    add(
        "alternate positions after a named origin",
        (partial(_skip, 0), partial(_skip, 1)),
        ("plunger", "g"),
        ("network", "e"),
        ("problem", "m"),
        ("harvest", "v"),
    )

    # Indexed references and compact records.
    add(
        "attach counts in original or opposite order",
        (partial(_expand, False), partial(_expand, True)),
        "m2j1b3",
        "p3o2d1",
        "v1x3q2",
        "f1k2h3",
    )
    add(
        "positions in a short roster from either end",
        (
            lambda s, t: "".join(str(1 + s.index(c)) for c in t),
            lambda s, t: "".join(str(1 + s[::-1].index(c)) for c in t),
        ),
        ("taco", "ct"),
        ("hike", "hi"),
        ("yard", "ay"),
        ("plum", "pm"),
    )
    add(
        "place a requested subsequence beside the remainder",
        (lambda s, t: t + _rest(s, t), lambda s, t: _rest(s, t) + t),
        ("toast", "sa"),
        ("viola", "iv"),
        ("straw", "wr"),
        ("juice", "ei"),
    )
    add(
        "lookup across two rosters by parallel or opposing columns",
        (
            lambda s, v, k: "".join(v[s.index(c)] for c in k),
            lambda s, v, k: "".join(v[-1 - s.index(c)] for c in k),
        ),
        ("axe", "qub", "xea"),
        ("cup", "oak", "pcu"),
        ("sky", "tea", "yks"),
        ("low", "fir", "olw"),
    )

    # Editing short phrases.
    add(
        "omit common letters from just one word",
        (lambda s: _remove(s, True), lambda s: _remove(s, False)),
        "cake milk",
        "lake boat",
        "farm crow",
        "rock star",
    )
    add(
        "highlight word by initial match or exclusion",
        (partial(_highlight, True), partial(_highlight, False)),
        ("blue lime", "b"),
        ("gold foil", "f"),
        ("gray tint", "t"),
        ("cold lake", "c"),
    )
    add(
        "reattach a word boundary letter",
        (lambda s: s[:2] + " " + s[2] + s[4:], lambda s: s[:3] + s[4] + " " + s[5:]),
        "red bee",
        "ink pen",
        "sun ray",
        "hot tea",
    )
    add(
        "infix the middle word in a neighbor",
        (
            lambda s: s[0] + s[3:5] + s[1] + s[5:],
            lambda s: s[:3] + s[6] + s[3:5] + s[7],
        ),
        "to be or",
        "we go in",
        "it is on",
        "no if so",
    )
    return tuple(rows)
