"""Six paired in-memory operations for the notice transfer experiment."""

import html
import itertools
import json
import shlex
import textwrap
import unicodedata

FAMILIES = ("JSON", "HTML", "Unicode", "shlex", "textwrap", "itertools")
DESCRIPTIONS = (
    (
        "Sort object keys before serialization",
        "Escape characters outside the ASCII range",
    ),
    (
        "Escape quotation marks in text",
        "Decode character references into readable text",
    ),
    (
        "Compose base letters and combining marks",
        "Fold letter case for multilingual comparisons",
    ),
    (
        "Treat hash marks as introducing comments",
        "Keep punctuation within whitespace separated tokens",
    ),
    ("Split long words across lines", "Remove spaces at wrapped line endings"),
    ("Begin running totals with zero", "Keep unmatched items when pairing sequences"),
)

# Each setting has separate historical, inspection and final examples.
_INPUTS = (
    (
        (
            '{"size":3,"color":"red"}',
            '{"year":2021,"month":"May"}',
            '{"width":8,"depth":5}',
        ),
        ('{"fruit":"pêche"}', '{"town":"München"}', '{"greeting":"안녕"}'),
    ),
    (
        ('a "blue" boat', "the baker's shop", '"hot" or "cold"'),
        ("salt &amp; pepper", "price &#8364;7", "north&nbsp;gate"),
    ),
    (
        ("cafe\u0301", "pin\u0303ata", "a\u030angstro\u0308m"),
        ("Straße", "Fußball", "Maßstab"),
    ),
    (
        ("oak ash # trees", "red blue # colors", "sun moon # sky"),
        ("ripe fresh,green", "glass:clear wide", "bread+butter soft"),
    ),
    (
        ("blackberry", "sunflower", "lighthouse"),
        ("soft sand", "blue lake", "ripe pear"),
    ),
    (
        ("[3,5,7]", "[12,2,6]", "[4,8,11]"),
        ('[["tea","cake"],[3]]', '[["car"],[4,7]]', '[["pen","ink","pad"],[2,9]]'),
    ),
)


def _operate(family, axis, mode, text):
    if family == 0:
        value = json.loads(text)
        if axis == 0:
            return json.dumps(value, sort_keys=bool(mode))
        return json.dumps(value, ensure_ascii=bool(mode))

    if family == 1:
        if axis == 0:
            return html.escape(text, quote=bool(mode))
        return html.unescape(text) if mode else text

    if family == 2:
        if axis == 0:
            return unicodedata.normalize("NFC" if mode else "NFD", text)
        return text.casefold() if mode else text.lower()

    if family == 3:
        if axis == 0:
            return shlex.split(text, comments=bool(mode), posix=True)
        lexer = shlex.shlex(text, posix=True)
        lexer.whitespace_split = bool(mode)
        return list(lexer)

    if family == 4:
        if axis == 0:
            return textwrap.wrap(text, width=5, break_long_words=bool(mode))
        return textwrap.wrap(text, width=5, drop_whitespace=bool(mode))

    values = json.loads(text)
    if axis == 0:
        return list(itertools.accumulate(values, initial=0 if mode else None))
    left, right = values
    return list(
        itertools.zip_longest(left, right) if mode else zip(left, right, strict=False)
    )


def call(family: int, axis: int, mode: int, stage: str) -> tuple[str, str]:
    """Return one stage input and only the serialized native operation result."""
    if family not in range(6) or axis not in (0, 1) or mode not in (0, 1):
        raise ValueError("Invalid tool or setting")
    index = ("past", "probe", "target").index(stage)
    text = _INPUTS[family][axis][index]
    result = _operate(family, axis, mode, text)
    return text, json.dumps(result, ensure_ascii=False, separators=(",", ":"))
