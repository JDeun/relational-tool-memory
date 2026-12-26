"""R7447. Sixteen new pairs of deterministic text operations."""

import json
import posixpath
import re
import shlex
import textwrap
from collections import Counter
from difflib import SequenceMatcher
from itertools import dropwhile, groupby, takewhile
from pathlib import PurePosixPath
from urllib.parse import urlsplit

from rtm_repair_apimemo_text import _pair


def _longest(a, b):
    match = SequenceMatcher(None, a, b, autojunk=False).find_longest_match()
    return a[match.a : match.a + match.size]


def entries() -> tuple:
    """Each common argument tuple drives both operations independently."""
    return (
        _pair(
            ("reverse characters", "sort characters"),
            (lambda s: s[::-1], lambda s: "".join(sorted(s))),
            ("moth",),
            ("plume",),
            ("acorn",),
        ),
        _pair(
            ("rotate left", "rotate right"),
            (lambda s, n: s[n:] + s[:n], lambda s, n: s[-n:] + s[:-n]),
            ("velvet", 2),
            ("cabin", 1),
            ("blanket", 3),
        ),
        _pair(
            ("even zero-based positions", "odd zero-based positions"),
            (lambda s: s[::2], lambda s: s[1::2]),
            ("kitten",),
            ("zipper",),
            ("tunnel",),
        ),
        _pair(
            ("interleave equal-length words", "concatenate words"),
            (
                lambda a, b: "".join(x + y for x, y in zip(a, b, strict=True)),
                lambda a, b: a + b,
            ),
            ("arc", "dew"),
            ("sun", "fog"),
            ("braid", "curls"),
        ),
        _pair(
            ("dict.fromkeys keep first occurrences", "itertools.groupby collapse runs"),
            (
                lambda s: "".join(dict.fromkeys(s)),
                lambda s: "".join(k for k, _ in groupby(s)),
            ),
            ("pepper",),
            ("bamboo",),
            ("seesaw",),
        ),
        _pair(
            ("posixpath.commonprefix", "longest common suffix"),
            (
                lambda a, b: posixpath.commonprefix((a, b)),
                lambda a, b: posixpath.commonprefix((a[::-1], b[::-1]))[::-1],
            ),
            ("seafoam", "seabream"),
            ("carpool", "carol"),
            ("sunrise", "sunwise"),
        ),
        _pair(
            ("urllib.parse.urlsplit netloc", "urllib.parse.urlsplit path"),
            (lambda s: urlsplit(s).netloc, lambda s: urlsplit(s).path),
            ("//birch.dev/nut",),
            ("//dune.io/wind",),
            ("//reed.net/rush",),
        ),
        _pair(
            ("pathlib.PurePosixPath.stem", "pathlib.PurePosixPath.suffix"),
            (lambda s: PurePosixPath(s).stem, lambda s: PurePosixPath(s).suffix),
            ("cycle.tar.gz",),
            ("nap.map.svg",),
            ("wren.en.txt",),
        ),
        _pair(
            ("hex digits to ASCII text", "ASCII text to hex digits"),
            (
                lambda s: bytes.fromhex(s).decode("ascii"),
                lambda s: s.encode("ascii").hex(),
            ),
            ("736b79",),
            ("666f78",),
            ("6f776c",),
        ),
        _pair(
            ("textwrap.fill", "textwrap.shorten with ellipsis"),
            (
                textwrap.fill,
                lambda s, width: textwrap.shorten(s, width, placeholder="..."),
            ),
            ("one two six", 7),
            ("blue ink pen", 8),
            ("up the hill", 6),
        ),
        _pair(
            ("re.escape", "shlex.quote"),
            (re.escape, shlex.quote),
            ("a+b?",),
            ("x*y!",),
            ("f(z)",),
        ),
        _pair(
            ("json.dumps text", "builtins.repr text"),
            (json.dumps, repr),
            ("oat milk",),
            ("north",),
            ("rainbow",),
        ),
        _pair(
            ("word initials", "word finals"),
            (
                lambda *words: "".join(w[0] for w in words),
                lambda *words: "".join(w[-1] for w in words),
            ),
            ("tall", "blue", "sky"),
            ("wild", "red", "fox"),
            ("warm", "oak", "den"),
        ),
        _pair(
            ("Counter character intersection", "Counter character difference"),
            (
                lambda a, b: "".join((Counter(a) & Counter(b)).elements()),
                lambda a, b: "".join((Counter(a) - Counter(b)).elements()),
            ),
            ("abbccc", "bcd"),
            ("ddeeef", "deey"),
            ("ghiiij", "hhii"),
        ),
        _pair(
            ("itertools.takewhile alphabetic", "itertools.dropwhile alphabetic"),
            (
                lambda s: "".join(takewhile(str.isalpha, s)),
                lambda s: "".join(dropwhile(str.isalpha, s)),
            ),
            ("bee42",),
            ("wax7b",),
            ("jun_12",),
        ),
        _pair(
            (
                "difflib.SequenceMatcher longest common substring",
                "same-position matches",
            ),
            (
                _longest,
                lambda a, b: "".join(x for x, y in zip(a, b, strict=True) if x == y),
            ),
            ("abcd", "acdb"),
            ("stole", "solez"),
            ("rainbow", "trainow"),
        ),
    )
