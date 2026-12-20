"""Five pairs of format operations with distinct historical diagnostics."""

import base64
import configparser
import csv
import io
import re
import string
import struct
import xml.etree.ElementTree as ET


def _volume(options):
    parser = configparser.ConfigParser()
    parser.read_dict({"sizes": options})
    return parser.getint("sizes", "volume")


def _write(delimiter):
    with io.StringIO() as stream:
        writer = csv.writer(stream, delimiter=delimiter, quoting=csv.QUOTE_NONE)
        return writer.writerow(["alpha#beta,delta"])


def pairs():
    """Values are good, historical, near, far, near probe and far probe."""
    match = re.fullmatch(r"(?P<item>[a-z]+)", "paper")
    return [
        (
            (
                "base64.b64decode",
                lambda text: base64.b64decode(text, validate=True),
                ("cGVu", "cG=Vu", "cH=Vt", "--", "aH=Tu", "@@"),
            ),
            (
                "configparser.ConfigParser.getint",
                _volume,
                (
                    {"volume": "24"},
                    {"volume": "hi"},
                    {"volume": "no"},
                    {"count": "15"},
                    {"volume": "up"},
                    {"items": "6"},
                ),
            ),
        ),
        (
            (
                "str.index",
                "green".index,
                ("g", "x", "y", 19, "z", 23),
            ),
            (
                "string.Formatter.get_field",
                lambda key: string.Formatter().get_field(key, ("x",), {"aa": "y"}),
                ("aa", "2", "3", "label[0]", "4", "label[1]"),
            ),
        ),
        (
            (
                "str.encode",
                lambda text: str.encode(text, "latin-1"),
                ("oak", 3, 5, "한", 7, "들"),
            ),
            (
                "bytes.decode",
                lambda data: bytes.decode(data, "ascii"),
                (b"ash", 8, 9, b"\xf5", 10, b"\xf3"),
            ),
        ),
        (
            (
                "struct.iter_unpack",
                lambda buf: tuple(struct.iter_unpack(">H", buf)),
                (b"AB", "hello", "hi", b"a", "world", b"bcd"),
            ),
            (
                "re.Match.expand",
                match.expand,
                (r"\g<item>", r"\g<size>", r"\g<code>", r"\8", r"\g<tint>", r"\9"),
            ),
        ),
        (
            (
                "csv.writer",
                _write,
                ("|", "//", "::", ",", "~~", "#"),
            ),
            (
                "xml.etree.ElementTree.tostring",
                lambda method: ET.tostring(ET.Element("tree"), method=method),
                ("xml", ["item"], ["text"], "markup1", ["tree"], "markup2"),
            ),
        ),
    ]
