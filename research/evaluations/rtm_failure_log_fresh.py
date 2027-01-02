"""Eight independent pairs of in-memory failures with counterbalanced ordering."""

import datetime
import ipaddress
import re
import shlex
import string
import struct
import xml.etree.ElementTree as xml
import zlib

import numpy as np

NAMES = (
    "shlex",
    "xml",
    "datetime",
    "formatter",
    "regex",
    "ipaddress",
    "struct",
    "zlib",
)
MARKERS = ("birch", "buttercup")
ERRORS = (ValueError, xml.ParseError, re.error, struct.error, zlib.error)


def operations(name, marker):
    """Return two operations. Either one must fail on its own."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    if name == "shlex":
        return lambda: shlex.split(marker + '"'), lambda: shlex.split(marker + "\\")
    if name == "xml":
        return (
            lambda: xml.fromstring(f"<{marker}></x0>"),
            lambda: xml.fromstring(f"<{marker}>&missing;</{marker}>"),
        )
    if name == "datetime":
        return (
            lambda: datetime.date(2000 + len(marker) % 100, 13, 1),
            lambda: datetime.time(len(marker) % 24, 60),
        )
    if name == "formatter":
        formatter = string.Formatter()
        return (
            lambda: formatter.format(marker + "}"),
            lambda: formatter.format(marker + "{!$}", 0),
        )
    if name == "regex":
        return lambda: re.compile(marker + "["), lambda: re.compile(marker + ")")
    if name == "ipaddress":
        return (
            lambda: ipaddress.IPv4Address("1.2.3." + marker),
            lambda: ipaddress.IPv4Address(marker + ".2.3"),
        )
    if name == "struct":
        return (
            lambda: struct.pack("c", marker.encode() + b":x"),
            lambda: struct.pack("s?", marker.encode()),
        )
    if name == "zlib":
        return (
            lambda: zlib.decompress(b"!!" + marker.encode()),
            lambda: zlib.decompress(zlib.compress(marker.encode())[:-1]),
        )
    raise KeyError(name)


def redact(name, raw):
    """Strip locations, quoted input values and numerical error codes."""
    if name == "xml":
        return re.sub(r": line \d+, column \d+$", "", raw)
    if name == "regex":
        return re.sub(r" at position \d+$", "", raw)
    if name == "ipaddress":
        return raw.partition(" in '")[0]
    if name == "zlib":
        return re.sub(r"^Error -?\d+ while decompressing data: ", "", raw)
    return raw


def run(name, marker, reverse, strict):
    """An allowed first failure lets the second operation supply the visible log."""
    pair = operations(name, marker)
    for stage, op in enumerate(pair[::-1] if reverse else pair, start=1):
        try:
            op()
        except ERRORS as exc:
            if stage == 1 and not strict:
                continue
            raw = str(exc)
            return stage, type(exc).__name__, raw, redact(name, raw)
        raise ArithmeticError("Expected a native failure")
    raise ArithmeticError("No visible failure")


def validate(data):
    if data.shape != (8, 2, 2, 2, 8) or data.dtype.kind != "U":
        raise ValueError("Unexpected failure log layout")
    for i, j, rev, strict in np.ndindex(data.shape[:-1]):
        name, marker = NAMES[i], MARKERS[j]
        row = data[i, j, rev, strict]
        key = (name, marker, str(bool(rev)), str(bool(strict)), str(2 - strict))
        if tuple(row[:5]) != key:
            raise ValueError("Incorrect log or stage")
        klass, raw, clean = row[5:]
        if not klass or not clean or clean != redact(name, raw):
            raise ValueError("Invalid native diagnostic")
        if marker in clean or klass in clean or any(n in clean.lower() for n in NAMES):
            raise ValueError("Diagnostic identifies the input or tool")
    # Swapping both the order and the failure policy must hide the stage.
    np.testing.assert_array_equal(data[:, :, 0, :, 5:], data[:, :, 1, ::-1, 5:])
    np.testing.assert_array_equal(data[:, 0, :, :, -1], data[:, 1, :, :, -1])
    messages = data[:, 0, 0, :, -1]
    if len(set(messages.flat)) != 16:
        raise ValueError("Expected sixteen distinct messages")
    return messages


def collect():
    records = []
    for name in NAMES:
        for marker in MARKERS:
            for reverse in (False, True):
                for strict in (False, True):
                    result = run(name, marker, reverse, strict)
                    records.append((name, marker, reverse, strict, *result))
    data = np.array(records, dtype=str).reshape(8, 2, 2, 2, 8)
    validate(data)
    return data
