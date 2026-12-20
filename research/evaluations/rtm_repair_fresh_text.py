"""Independent text and binary format operations for the source correction test."""

import bz2
import codecs
import configparser
import csv
import difflib
import io
import json
import re
import struct
import unicodedata
from urllib.parse import urlsplit


def _write_row(row):
    with io.StringIO() as stream:
        return csv.DictWriter(stream, fieldnames=["name"]).writerow(row)


def pairs():
    """Each operation has good, historical, near, far and two distinct probe inputs."""
    return [
        (
            (
                "json.dumps",
                json.dumps,
                ({"a": 1}, {1}, {2}, {("x",): 1}, {3}, {("y",): 2}),
            ),
            (
                "csv.DictWriter.writerow",
                _write_row,
                (
                    {"name": "bee"},
                    ("ant",),
                    ("owl",),
                    {"nme": "cat"},
                    ("fox",),
                    {"ame": "bat"},
                ),
            ),
        ),
        (
            (
                "configparser.ConfigParser.set",
                lambda s: configparser.ConfigParser().set("DEFAULT", "tone", s),
                ("tan", "4%", "5%", 100, "6%", 101),
            ),
            (
                "str.format",
                lambda s: s.format(row=7),
                (
                    "line {row}",
                    "start {column}",
                    "end {column}",
                    "row {row",
                    "middle {column}",
                    "line {row",
                ),
            ),
        ),
        (
            (
                "re.sub",
                lambda replacement: re.sub(r"(town)", replacement, "town"),
                (r"\1", r"\2", r"\3", 78, r"\4", 79),
            ),
            (
                "unicodedata.name",
                unicodedata.name,
                ("K", "aa", "bb", "\x01", "cc", "\x02"),
            ),
        ),
        (
            (
                "struct.pack",
                lambda value: struct.pack(">H", value),
                (24, 69000, 70000, "c", 78000, "d"),
            ),
            (
                "bz2.compress",
                lambda level: bz2.compress(b"item", compresslevel=level),
                (3, "3", "4", -1, "5", -2),
            ),
        ),
        (
            (
                "codecs.ascii_encode",
                codecs.ascii_encode,
                ("bib", "ê", "á", 5, "ò", 6),
            ),
            (
                "urllib.parse.urlsplit",
                urlsplit,
                ("note?a=1", "//[oak", "//[elm", 40, "//[ash", 41),
            ),
        ),
        (
            (
                "difflib.SequenceMatcher",
                lambda seq: difflib.SequenceMatcher(None, "bird", seq),
                (("b", "i"), (["a"],), (["b"],), 17, (["c"],), 19),
            ),
            (
                "str.maketrans",
                str.maketrans,
                ({"a": "b"}, {"xx": "a"}, {"yy": "b"}, 42, {"zz": "c"}, 43),
            ),
        ),
    ]
