"""Development operations for localizing an input fault in a pair of calls."""

import binascii
import codecs
import csv
import datetime
import decimal
import fractions
import itertools
import json
import math
import re
import statistics
import string
import struct
import textwrap
from collections import deque


def pairs():
    """Each input tuple contains good, historical, near, far and two probe cases."""
    return [
        (
            (
                "json.loads",
                json.loads,
                ('{"id":1}', '{"id":}', '{"kg":}', 11, '{"cm":}', 21),
            ),
            (
                "csv.reader",
                lambda row: next(csv.reader([row], strict=True)),
                (
                    '"pear",2',
                    '"apple,1',
                    '"orange,3',
                    b"fruit,4",
                    '"banana,5',
                    b"plum,6",
                ),
            ),
        ),
        (
            (
                "datetime.date.fromisoformat",
                datetime.date.fromisoformat,
                (
                    "2025-12-04",
                    "2025-13-01",
                    "2025-14-09",
                    20250101,
                    "2025-15-02",
                    20250104,
                ),
            ),
            (
                "re.compile",
                re.compile,
                ("[abc]", "[ab", "[cd", 12, "[ef", 34),
            ),
        ),
        (
            (
                "decimal.Decimal",
                lambda value: decimal.Decimal(
                    value, context=decimal.Context(traps=[decimal.InvalidOperation])
                ),
                ("31.50", "1.2.3", "4.5.6", {"price": 4}, "7.8.9", {"price": 7}),
            ),
            (
                "fractions.Fraction",
                fractions.Fraction,
                ("3/4", "1/0", "2/0", "five", "3/0", "seven"),
            ),
        ),
        (
            (
                "struct.unpack",
                lambda value: struct.unpack(">HH", value),
                (b"abcd", b"a", b"bc", "nine", b"def", "tens"),
            ),
            (
                "codecs.decode",
                lambda value: codecs.decode(value, "utf-8"),
                (b"labels", b"\xffa", b"\xffb", 23, b"\xffc", 37),
            ),
        ),
        (
            (
                "math.sqrt",
                math.sqrt,
                (16, -1, -4, "nine", -9, "ten"),
            ),
            (
                "statistics.stdev",
                statistics.stdev,
                ((3, 4, 5), (7,), (8,), 2, (9,), 5),
            ),
        ),
        (
            (
                "string.Template.substitute",
                lambda text: string.Template(text).substitute(count=5),
                (
                    "items $count",
                    "items $total",
                    "stock $total",
                    "items $!",
                    "boxes $total",
                    "boxes $?",
                ),
            ),
            (
                "binascii.unhexlify",
                binascii.unhexlify,
                ("4142", "a11", "b22", 65, "c33", 66),
            ),
        ),
        (
            (
                "collections.deque",
                lambda limit: deque(("pen", "paper"), maxlen=limit),
                (2, -1, -2, 1.5, -3, 2.5),
            ),
            (
                "itertools.combinations",
                lambda size: tuple(itertools.combinations("abcd", size)),
                (2, -4, -5, "two", -6, "three"),
            ),
        ),
        (
            (
                "builtins.chr",
                chr,
                (90, 0x110000, 0x110001, (65,), 0x110002, (66,)),
            ),
            (
                "textwrap.wrap",
                lambda width: textwrap.wrap("fresh local produce", width=width),
                (8, 0, -5, "small", -7, "large"),
            ),
        ),
    ]
