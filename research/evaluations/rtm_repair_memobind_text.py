"""R7475. Held-out text operations on three calls each."""

import csv
import re
import shlex
import string
from collections import Counter
from datetime import date
from email.utils import parseaddr
from fnmatch import fnmatchcase
from itertools import groupby, pairwise
from pathlib import PurePosixPath

from rtm_repair_apimemo_text import _pair


def _flip_letters(letters):
    table = str.maketrans(letters, letters.swapcase())
    return lambda s: s.translate(table)


def _identifier(first, *rest):
    return first + "".join(word.capitalize() for word in rest)


def _runs(s):
    return "".join(k + str(len(list(run))) for k, run in groupby(s))


def _totals(s):
    return "".join(k + str(count) for k, count in Counter(s).items())


def _select(pattern, a, b, *, glob):
    def accepts(word):
        return fnmatchcase(word, pattern) if glob else re.fullmatch(pattern, word)

    (match,) = (word for word in (a, b) if accepts(word))
    return match


def entries() -> tuple:
    vowels = "aeiouAEIOU"
    consonants = "".join(c for c in string.ascii_letters if c not in vowels)
    return (
        _pair(
            ("str.find", "str.rfind"),
            (str.find, str.rfind),
            ("agenda", "a"),
            ("civic", "i"),
            ("potato", "t"),
        ),
        _pair(
            (
                "snake case from lowercase words",
                "lower camel case from lowercase words",
            ),
            (lambda *words: "_".join(words), _identifier),
            ("blue", "kite"),
            ("soft", "rain"),
            ("map", "tile", "size"),
        ),
        _pair(
            ("toggle vowel case", "toggle consonant case"),
            (_flip_letters(vowels), _flip_letters(consonants)),
            ("Reef",),
            ("cIdEr",),
            ("OliVe",),
        ),
        _pair(
            ("decimal text to octal", "decimal text to hexadecimal"),
            (lambda s: format(int(s), "o"), lambda s: format(int(s), "x")),
            ("-42",),
            ("100",),
            ("254",),
        ),
        _pair(
            ("csv.reader fields", "shlex.split words"),
            (lambda s: next(csv.reader([s])), shlex.split),
            ("a,b c",),
            ("jam pie,tin",),
            ('"x y",z',),
        ),
        _pair(
            ("PurePosixPath.with_name", "PurePosixPath.joinpath"),
            (
                lambda p, n: str(PurePosixPath(p).with_name(n)),
                lambda p, n: str(PurePosixPath(p).joinpath(n)),
            ),
            ("box/hat", "peg"),
            ("a/b/cat", "dog"),
            ("art/ink", "pen"),
        ),
        _pair(
            ("first parenthesized span", "widest parenthesized span"),
            (
                lambda s: re.search(r"\((.*?)\)", s)[1],
                lambda s: re.search(r"\((.*)\)", s)[1],
            ),
            ("r(ab)s(c)",),
            ("d(x)(yz)",),
            ("one(ox)and(elk)",),
        ),
        _pair(
            ("ISO date to day/month/year", "ISO date to month/day/year"),
            (
                lambda s: date.fromisoformat(s).strftime("%d/%m/%Y"),
                lambda s: date.fromisoformat(s).strftime("%m/%d/%Y"),
            ),
            ("2024-03-11",),
            ("2025-12-06",),
            ("2026-09-08",),
        ),
        _pair(
            ("email.utils.parseaddr display name", "email.utils.parseaddr mailbox"),
            (lambda s: parseaddr(s)[0], lambda s: parseaddr(s)[1]),
            ("Ivy <i@fog.test>",),
            ("Pia <p@bay.test>",),
            ("Leo <l@elm.test>",),
        ),
        _pair(
            ("reverse spelling within words", "reverse word order"),
            (
                lambda s: " ".join(word[::-1] for word in s.split()),
                lambda s: " ".join(reversed(s.split())),
            ),
            ("fox on ice",),
            ("dark sky",),
            ("a long nap",),
        ),
        _pair(
            ("adjacent character bigrams", "nonoverlapping character pairs"),
            (
                lambda s: [a + b for a, b in pairwise(s)],
                lambda s: [s[i : i + 2] for i in range(0, len(s), 2)],
            ),
            ("moss",),
            ("kite",),
            ("pond",),
        ),
        _pair(
            ("run length notation", "total frequency notation"),
            (_runs, _totals),
            ("aabbaa",),
            ("ccddc",),
            ("xyyxxz",),
        ),
        _pair(
            ("UTF-16 little endian", "UTF-16 big endian"),
            (lambda s: s.encode("utf-16le"), lambda s: s.encode("utf-16be")),
            ("Az",),
            ("k9",),
            ("U!",),
        ),
        _pair(
            ("surname first with comma", "given initial before surname"),
            (
                lambda first, last: f"{last}, {first}",
                lambda first, last: f"{first[0]}. {last}",
            ),
            ("Ada", "Cole"),
            ("Sam", "Reed"),
            ("Maya", "Bennett"),
        ),
        _pair(
            (
                "fnmatchcase wildcard selection",
                "regular expression full match selection",
            ),
            (
                lambda p, a, b: _select(p, a, b, glob=True),
                lambda p, a, b: _select(p, a, b, glob=False),
            ),
            ("ca?t", "cat", "cart"),
            ("co?t", "coat", "cot"),
            ("pa?n", "pan", "pawn"),
        ),
        _pair(
            ("shortest word in a phrase", "longest word in a phrase"),
            (lambda s: min(s.split(), key=len), lambda s: max(s.split(), key=len)),
            ("dew on stone",),
            ("silver blue sun",),
            ("green tea",),
        ),
    )
