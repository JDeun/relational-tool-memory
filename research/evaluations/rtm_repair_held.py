"""Held pairs of independent, in-memory standard-library input checks."""

import difflib
import inspect
import ipaddress
import ntpath
import posixpath
import unicodedata
import weakref
from collections.abc import Callable
from encodings import utf_16_le, utf_32_be
from pathlib import PurePosixPath
from urllib.parse import parse_qsl


def pairs():
    """Values in each row are good, history, near, far, near probe, far probe."""
    path = PurePosixPath("layout/front.svg")
    signature = inspect.signature(divmod)
    return [
        (
            (
                "urllib.parse.parse_qsl",
                lambda s: parse_qsl(s, strict_parsing=True, max_num_fields=2),
                ("a=1", "tint", "hue", "a=1&b=2&c=3", "tone", "d=4&e=5&f=6"),
            ),
            (
                "PurePosixPath.with_suffix",
                path.with_suffix,
                (".pdf", "png", "jpg", 7, "gif", 8),
            ),
        ),
        (
            (
                "ipaddress.IPv6Network",
                ipaddress.IPv6Network,
                (
                    "2001:db8::/64",
                    "2001:db8::1/64",
                    "2001:db8::2/64",
                    "2001:db8::/135",
                    "2001:db8::3/64",
                    "2001:db8::/136",
                ),
            ),
            (
                "unicodedata.lookup",
                unicodedata.lookup,
                (
                    "LATIN CAPITAL LETTER A",
                    "CERAMIC VIOLET",
                    "CERAMIC TULIP",
                    21,
                    "CERAMIC IRIS",
                    22,
                ),
            ),
        ),
        (
            (
                "ntpath.commonpath",
                ntpath.commonpath,
                (
                    ("X:/art", "X:/art/ink"),
                    ("X:/art", "Y:/art"),
                    ("X:/art", "Z:/art"),
                    ("X:/art", "X:ink"),
                    ("X:/art", "W:/art"),
                    ("X:/art", "X:oil"),
                ),
            ),
            (
                "weakref.WeakValueDictionary",
                lambda x: len(weakref.WeakValueDictionary(x)),
                ({}, {"oak": 1}, {"ash": 2}, [("fir",)], {"elm": 3}, [("yew",)]),
            ),
        ),
        (
            (
                "encodings.utf_16_le.decode",
                utf_16_le.decode,
                (b"A\x00", b"K", b"M", b"\x00\xdc", b"N", b"\x01\xdc"),
            ),
            (
                "inspect.Signature.bind divmod",
                lambda x: signature.bind(*x),
                ((9, 2), (9, 2, 1), (7, 3, 2), (8,), (5, 2, 4), (6,)),
            ),
        ),
        (
            (
                "difflib.get_close_matches",
                lambda x: difflib.get_close_matches("reed", ("red", "seed"), *x),
                ((1, 0.5), (0, 0.5), (-1, 0.5), (2, 1.2), (-2, 0.5), (2, 1.3)),
            ),
            (
                "PurePosixPath.relative_to",
                path.relative_to,
                ("layout", "draft", "proof", 14, "print", 15),
            ),
        ),
        (
            (
                "collections.abc.Callable",
                lambda x: Callable[x],
                (([str], int), (1, int), (2, int), (str,), (3, int), (float,)),
            ),
            (
                "unicodedata.normalize",
                lambda form: unicodedata.normalize(form, "e\u0301"),
                ("NFC", "NFA", "NFB", 35, "NFE", 36),
            ),
        ),
        (
            (
                "ipaddress.IPv4Address",
                ipaddress.IPv4Address,
                (
                    "192.0.2.20",
                    "192.0.2.300",
                    "192.0.2.320",
                    b"\xc0\x00\x02",
                    "192.0.2.340",
                    b"\xc6\x33\x64",
                ),
            ),
            (
                "posixpath.join",
                lambda x: posixpath.join("gallery", x),
                ("frame", b"canvas", b"panel", 17, b"glass", 18),
            ),
        ),
        (
            (
                "unicodedata.numeric",
                unicodedata.numeric,
                ("5", "q", "r", "six", "s", "ten"),
            ),
            (
                "encodings.utf_32_be.decode",
                utf_32_be.decode,
                (
                    b"\x00\x00\x00A",
                    b"\x00\x11\x00\x00",
                    b"\x00\x11\x00\x01",
                    "loom",
                    b"\x00\x11\x00\x02",
                    "weft",
                ),
            ),
        ),
    ]
