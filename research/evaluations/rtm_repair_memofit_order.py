"""R7596. Locations, sequence retrieval, and permutations on matched arguments."""

from collections import Counter
from itertools import accumulate, pairwise, permutations
from math import prod

from rtm_repair_apimemo_text import _pair


def _parity(s, n):
    return next(
        i for i, (a, b) in enumerate(pairwise(map(int, s))) if a % 2 == b % 2 == n
    )


def _types(s, n):
    return next(i for i in range(len(s) - 2) if len(set(s[i : i + 3])) == n)


def _neighbors(s, marker, diagonal):
    i, j = divmod(s.index(marker), 4)
    steps = (
        ((-1, 1), (1, 1), (1, -1), (-1, -1))
        if diagonal
        else ((-1, 0), (0, 1), (1, 0), (0, -1))
    )
    return "".join(s[4 * ((i + a) % 4) + (j + b) % 4] for a, b in steps)


def _reach(s, level):
    # The running balance is the number of odd digits minus the number of even digits.
    return list(accumulate(1 if int(c) % 2 else -1 for c in s)).index(level)


def _ranking(s, scores, high):
    order = sorted(range(len(s)), key=scores.__getitem__, reverse=high)
    return "".join(s[i] for i in order[:2])


def _mismatch(s, query, choose):
    def distance(i):
        return sum(s[i + j] != c for j, c in enumerate(query))

    return choose(range(len(s) - len(query) + 1), key=distance)


def _path(s, i):
    result = s[i]
    while i:
        i = (i - 1) // 2
        result += s[i]
    return result


def _next(s, step):
    words = sorted(set(permutations(s)))
    return "".join(words[words.index(tuple(s)) + step])


def _jobs(s, priority):
    return "".join(x for _, x in sorted(zip(priority, s, strict=True)))


def _cache(s, hits, front):
    entries = list(s)
    for c in hits:
        i = entries.index(c)
        entries.insert(0 if front else max(i - 1, 0), entries.pop(i))
    return "".join(entries)


def _fold(s, prefix):
    if prefix:
        return s[:4][::-1] + s[4:]
    return s[:-4] + s[-4:][::-1]


def _palindrome(s, descending):
    side = "".join(
        c * (n // 2) for c, n in sorted(Counter(s).items(), reverse=descending)
    )
    return side + side[::-1]


def _repetitions(s, first):
    singles = "".join(c for i, c in enumerate(s) if c not in s[:i])
    extra = "".join(c for i, c in enumerate(s) if c in s[:i])
    return singles + extra if first else extra + singles


def _concatenate(xs, choose):
    return list(choose(permutations(xs), key=lambda p: "".join(map(str, p))))


def entries() -> tuple:
    return build(_pair)


def build(_pair) -> tuple:
    return (
        _pair(
            ("first adjacent odd digits", "first adjacent even digits"),
            (lambda s: _parity(s, 1), lambda s: _parity(s, 0)),
            ("1324657924",),
            ("2374768201",),
            ("2523467293",),
        ),
        _pair(
            ("first triple of one symbol", "first triple of three different symbols"),
            (lambda s: _types(s, 1), lambda s: _types(s, 3)),
            ("444973644",),
            ("388888126",),
            ("525222267",),
        ),
        _pair(
            ("edge neighbors on wrapped grid", "corner neighbors on wrapped grid"),
            (lambda s, c: _neighbors(s, c, False), lambda s, c: _neighbors(s, c, True)),
            ("abcdefghijklmnop", "f"),
            ("qrstuvwxyzabcdef", "a"),
            ("pineapplepiecake", "l"),
        ),
        _pair(
            ("first step reaching level two", "first step reaching one below zero"),
            (lambda s: _reach(s, 2), lambda s: _reach(s, -1)),
            ("132405212",),
            ("237541605",),
            ("123457860",),
        ),
        _pair(
            ("identifiers of two highest scores", "identifiers of two lowest scores"),
            (lambda s, r: _ranking(s, r, True), lambda s, r: _ranking(s, r, False)),
            ("fresco", "491628"),
            ("jigsaw", "526791"),
            ("thread", "647823"),
        ),
        _pair(
            ("fewest substitutions alignment", "most substitutions alignment"),
            (lambda s, t: _mismatch(s, t, min), lambda s, t: _mismatch(s, t, max)),
            ("47329873473", "473"),
            ("11611161611", "111"),
            ("68222624444", "222"),
        ),
        _pair(
            (
                "successive letters along increasing word offsets",
                "successive letters along decreasing word offsets",
            ),
            (
                lambda s: "".join(w[i] for i, w in enumerate(s.split())),
                lambda s: "".join(w[-1 - i] for i, w in enumerate(s.split())),
            ),
            ("sea dew sky",),
            ("ice sun oak",),
            ("fox red elm",),
        ),
        _pair(
            ("binary tree path from root", "binary tree path to root"),
            (lambda s, i: _path(s, i)[::-1], _path),
            ("nectars", 5),
            ("quartzy", 4),
            ("gorilla", 6),
        ),
        _pair(
            ("lexicographic successor spelling", "lexicographic predecessor spelling"),
            (lambda s: _next(s, 1), lambda s: _next(s, -1)),
            ("bark",),
            ("mist",),
            ("drum",),
        ),
        _pair(
            ("shortest processing time first", "earliest due date first"),
            (lambda s, t, d: _jobs(s, t), lambda s, t, d: _jobs(s, d)),
            ("ABCD", "3412", "2143"),
            ("WXYZ", "2413", "4132"),
            ("KLMN", "4321", "3142"),
        ),
        _pair(
            ("stable order by digit sum", "stable order by digit product"),
            (
                lambda xs: sorted(xs, key=lambda x: sum(map(int, str(x)))),
                lambda xs: sorted(xs, key=lambda x: prod(map(int, str(x)))),
            ),
            ([42, 27, 33, 51],),
            ([72, 23, 41, 35],),
            ([81, 37, 44, 25],),
        ),
        _pair(
            ("cache access move to front", "cache access exchange with predecessor"),
            (lambda s, h: _cache(s, h, True), lambda s, h: _cache(s, h, False)),
            ("brake", "ea"),
            ("cloud", "dl"),
            ("spine", "ne"),
        ),
        _pair(
            (
                "reverse overlapping prefix then suffix",
                "reverse overlapping suffix then prefix",
            ),
            (
                lambda s: _fold(_fold(s, True), False),
                lambda s: _fold(_fold(s, False), True),
            ),
            ("pantry",),
            ("burden",),
            ("piston",),
        ),
        _pair(
            (
                "lexicographically least palindrome rearrangement",
                "lexicographically greatest palindrome rearrangement",
            ),
            (lambda s: _palindrome(s, False), lambda s: _palindrome(s, True)),
            ("aabbcc",),
            ("xlyylx",),
            ("utstus",),
        ),
        _pair(
            (
                "first appearances followed by repeats",
                "repeats followed by first appearances",
            ),
            (lambda s: _repetitions(s, True), lambda s: _repetitions(s, False)),
            ("teeth",),
            ("bobby",),
            ("leeks",),
        ),
        _pair(
            (
                "least concatenated decimal numeral",
                "greatest concatenated decimal numeral",
            ),
            (lambda xs: _concatenate(xs, min), lambda xs: _concatenate(xs, max)),
            ([5, 52, 7, 72],),
            ([3, 39, 8, 84],),
            ([2, 21, 6, 69],),
        ),
    )
