"""R7488. Sixteen held-out control pairs without position or order recovery."""

import statistics
import string
import unicodedata
from datetime import time
from fractions import Fraction
from urllib.parse import urlencode
from xml.sax.saxutils import quoteattr

from rtm_repair_memobind_numeric import _pair


def _attribute(fields):
    ((name, value),) = fields.items()
    return name + "=" + quoteattr(value)


def _minutes(clock):
    t = time.fromisoformat(clock)
    return t.hour * 60 + t.minute


def entries() -> tuple:
    """Eight numerical pairs followed by eight textual or structured pairs."""
    vowels = "aeiouAEIOU"
    consonants = set(string.ascii_letters).difference(vowels)
    punctuation = str.maketrans("", "", string.punctuation)
    whitespace = str.maketrans("", "", string.whitespace)
    return (
        _pair(
            ("cuboid volume", lambda a, b, c: a * b * c),
            ("cuboid surface area", lambda a, b, c: 2 * (a * b + b * c + a * c)),
            (3, 4, 6),
            (5, 2, 7),
            (4, 3, 8),
        ),
        _pair(
            ("Celsius to Fahrenheit", lambda x: x * 9 / 5 + 32),
            ("Fahrenheit to Celsius", lambda x: (x - 32) * 5 / 9),
            (50,),
            (95,),
            (-85,),
        ),
        _pair(
            (
                "whole cents after percentage discount",
                lambda c, p: c * (100 - p) // 100,
            ),
            ("whole cents after percentage markup", lambda c, p: c * (100 + p) // 100),
            (200, 15),
            (350, 20),
            (480, 25),
        ),
        _pair(
            ("sum of positive entries", lambda xs: sum(x for x in xs if x > 0)),
            ("sum of negative entries", lambda xs: sum(x for x in xs if x < 0)),
            ([7, -4, 6, -5],),
            ([8, -3, -7],),
            ([-6, 1, -2, 4],),
        ),
        _pair(
            (
                "harmonic mean rounded to three decimals",
                lambda xs: round(statistics.harmonic_mean(xs), 3),
            ),
            (
                "geometric mean rounded to three decimals",
                lambda xs: round(statistics.geometric_mean(xs), 3),
            ),
            ([4, 16],),
            ([2, 18],),
            ([7, 14, 28],),
        ),
        _pair(
            ("complex conjugate", complex.conjugate),
            ("complex reciprocal", lambda z: 1 / z),
            (1 + 1j,),
            (-2 + 2j,),
            (4 - 4j,),
        ),
        _pair(
            (
                "reduced share as integer ratio",
                lambda n, d: Fraction(n, d).as_integer_ratio(),
            ),
            (
                "reduced remaining share as integer ratio",
                lambda n, d: Fraction(d - n, d).as_integer_ratio(),
            ),
            (16, 40),
            (15, 35),
            (21, 56),
        ),
        _pair(
            (
                "inventory value by price",
                lambda stock: sum(price * n for price, n in stock.items()),
            ),
            ("inventory unit total", lambda stock: sum(stock.values())),
            ({4: 9, 7: 6},),
            ({6: 11, 9: 8},),
            ({3: 14, 8: 9},),
        ),
        _pair(
            ("form URL field", urlencode),
            ("XML attribute", _attribute),
            ({"ink": "sky blue"},),
            ({"id": "a+b"},),
            ({"tag": "x/y"},),
        ),
        _pair(
            ("one-place percentage text", lambda s: format(float(s), ".1%")),
            ("two-place scientific text", lambda s: format(float(s), ".2e")),
            ("0.125",),
            ("2.75",),
            ("0.035",),
        ),
        _pair(
            ("unicodedata.name", unicodedata.name),
            ("unicodedata.category", unicodedata.category),
            ("%",),
            ("+",),
            ("4",),
        ),
        _pair(
            ("ASCII vowel count", lambda s: sum(c in vowels for c in s)),
            ("ASCII consonant count", lambda s: sum(c in consonants for c in s)),
            ("mask",),
            ("jacket",),
            ("rhythms",),
        ),
        _pair(
            ("delete ASCII punctuation", lambda s: s.translate(punctuation)),
            ("delete ASCII whitespace", lambda s: s.translate(whitespace)),
            ("red, fox!",),
            ("hi: all.",),
            ("oak + ash",),
        ),
        _pair(
            ("Markdown emphasis", lambda s: f"*{s}*"),
            ("HTML emphasis", lambda s: f"<em>{s}</em>"),
            ("note",),
            ("key",),
            ("aside",),
        ),
        _pair(
            ("parse octal literal", lambda s: int(s, 8)),
            ("parse hexadecimal literal", lambda s: int(s, 16)),
            ("31",),
            ("53",),
            ("104",),
        ),
        _pair(
            ("clock minutes since midnight", _minutes),
            ("clock minutes to next midnight", lambda s: 1440 - _minutes(s)),
            ("03:45",),
            ("11:20",),
            ("17:30",),
        ),
    )
