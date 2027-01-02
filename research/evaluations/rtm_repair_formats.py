"""Four calibration pairs followed by four held document and format pairs."""

import array
import bisect
import calendar
import cmath
import configparser
import email.utils
import functools
import graphlib
import gzip
import io
import operator
import random
import shlex
import xml.etree.ElementTree as ET
import zlib

import tomllib


def pairs():
    """Values are good, historical, near, far, near probe and far probe."""
    return [
        (
            (
                "array.array",
                lambda v: array.array("B", [v]),
                (201, 256, 298, 3.25, 302, 4.75),
            ),
            (
                "operator.getitem",
                lambda i: operator.getitem(("sun", "mon"), i),
                (1, "first", "second", 3, "third", 4),
            ),
        ),
        (
            (
                "calendar.monthrange",
                lambda month: calendar.monthrange(2028, month),
                (6, "spring", "summer", 13, "autumn", 15),
            ),
            (
                "bisect.bisect_left",
                lambda lo: bisect.bisect_left([7, 11, 19], 10, lo=lo),
                (0, -1, -2, (1,), -3, (2,)),
            ),
        ),
        (
            (
                "random.Random.randrange",
                lambda stop: random.Random(42).randrange(stop),
                (53, -4, -5, "12", -6, "14"),
            ),
            (
                "cmath.exp",
                cmath.exp,
                (1j, "7j", "9j", 810, "11j", 850),
            ),
        ),
        (
            (
                "graphlib.TopologicalSorter.static_order",
                lambda graph: tuple(graphlib.TopologicalSorter(graph).static_order()),
                (
                    {"b": ["a"]},
                    {"x": 1},
                    {"y": 2},
                    {"a": ["a"]},
                    {"z": 3},
                    {"c": ["c"]},
                ),
            ),
            (
                "functools.reduce",
                lambda values: functools.reduce(operator.truediv, values),
                ((12, 3), (1, 0), (3, 0), (6, "j"), (5, 0), (7, "d")),
            ),
        ),
        (
            (
                "configparser.ConfigParser.read_string",
                lambda text: configparser.ConfigParser().read_string(text),
                (
                    "[tree]\nname=oak",
                    "name=oak",
                    "name=elm",
                    "[aa]\n[aa]",
                    "name=ash",
                    "[bb]\n[bb]",
                ),
            ),
            (
                "tomllib.loads",
                tomllib.loads,
                ('leaf="green"', "[tree", "[bark", "a=+", "[stem", "b=+"),
            ),
        ),
        (
            (
                "xml.etree.ElementTree.fromstring",
                lambda text: ET.fromstring(text).tag,
                ("<r/>", "<a></b>", "<c></d>", "<e>", "<f></g>", "<h>"),
            ),
            (
                "shlex.split",
                shlex.split,
                ("'two words'", "'red", "'green", "red\\", "'blue", "blue\\"),
            ),
        ),
        (
            (
                "email.utils.parsedate_to_datetime",
                email.utils.parsedate_to_datetime,
                (
                    "Thu, 11 Jan 2001 13:00:00 +0000",
                    "yesterday",
                    "tomorrow",
                    "Fri, 12 Jan 2001 29:00:00 +0000",
                    "tonight",
                    "Sat, 13 Jan 2001 25:00:00 +0000",
                ),
            ),
            (
                "io.StringIO",
                lambda newline: io.StringIO("line\n", newline=newline).getvalue(),
                ("\n", "ab", "cd", 109, "ef", 110),
            ),
        ),
        (
            (
                "gzip.decompress",
                gzip.decompress,
                (
                    gzip.compress(b"report", mtime=0),
                    b"--",
                    b"..",
                    b"\x1f\x8b",
                    b"//",
                    b"\x1f\x8b\x08",
                ),
            ),
            (
                "zlib.decompress",
                zlib.decompress,
                (zlib.compress(b"notes"), b"zz", b"yy", "memo", b"xx", "notes"),
            ),
        ),
    ]
