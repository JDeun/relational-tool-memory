"""Counterbalanced in-memory operations with two independent accounts of each input."""

import array
import collections
import decimal
import fractions
import graphlib
import itertools
import re
import statistics
import textwrap
import unicodedata
import urllib.parse
import uuid
from pathlib import PurePosixPath

import numpy as np

NAMES = (
    "urlparse",
    "purepath",
    "textwrap",
    "unicodedata",
    "uuid",
    "decimal",
    "fractions",
    "array",
    "itertools",
    "statistics",
    "graphlib",
    "collections",
)
MARKERS = ("birch", "buttercup")
NOTES = {
    "urlparse": (
        (
            "The host starts with a bracket that never closes.",
            "A web address leaves the host literal unfinished.",
        ),
        (
            "The service endpoint in the address is numbered 99999.",
            "The service number in the address consists of five nines.",
        ),
    ),
    "purepath": (
        (
            "A proposed filename includes a directory separator.",
            "The replacement leaf contains a folder and a slash.",
        ),
        (
            "The proposed extension lacks a leading dot.",
            "The replacement file ending consists entirely of letters.",
        ),
    ),
    "textwrap": (
        (
            "The requested line has no room for any characters.",
            "The column budget for wrapping prose is zero.",
        ),
        (
            "The shortening marker spans several characters in a single column.",
            "A one-column summary reserves space for an ellipsis in brackets.",
        ),
    ),
    "unicodedata": (
        (
            "The requested canonicalization scheme uses a made-up label.",
            "A custom spelling replaces the usual text normalization code.",
        ),
        (
            "The symbol lookup receives an invented descriptive label.",
            "The input asks for a glyph by a fictional name.",
        ),
    ),
    "uuid": (
        (
            "The binary identifier contains seventeen padding bytes plus a label.",
            "The identifier payload exceeds the space available in sixteen octets.",
        ),
        (
            "The identifier arrives as a single numeric component.",
            "A tuple supplies only one part of the identifier.",
        ),
    ),
    "decimal": (
        (
            "The number encodes its polarity with the code two.",
            "The positive or negative flag contains a two.",
        ),
        (
            "A single digit slot contains a number larger than nine.",
            "A coefficient entry holds a value of ten or more.",
        ),
    ),
    "fractions": (
        (
            "The proposed ratio consists of letters followed by a question mark.",
            "The numeric reader receives a word ending in punctuation.",
        ),
        (
            "The approximation sets a zero limit for the denominator.",
            "The lower part of the fraction is capped at zero.",
        ),
    ),
    "array": (
        (
            "A negative count goes into a slot for unsigned bytes.",
            "The input to an unsigned storage cell is below zero.",
        ),
        (
            "The byte stream ends partway through a machine integer.",
            "A dangling byte follows the last complete integer in the buffer.",
        ),
    ),
    "itertools": (
        (
            "The slice advances by zero elements at a time.",
            "The iterator is asked to move without advancing its index.",
        ),
        (
            "The requested permutation length is one and a half.",
            "A fractional length is supplied for each arrangement of letters.",
        ),
    ),
    "statistics": (
        (
            "The reciprocal average includes a measurement below zero.",
            "One observation in the harmonic average is negative.",
        ),
        (
            "A sample spread estimate uses just one observation.",
            "The standard deviation calculation receives a solitary measurement.",
        ),
    ),
    "graphlib": (
        (
            "The task depends directly on itself.",
            "A dependency points back to the very same job.",
        ),
        (
            "An unassigned job is marked complete.",
            "The scheduler receives completion for a task it never issued.",
        ),
    ),
    "collections": (
        (
            "The requested queue capacity is below zero.",
            "The container receives a negative bound on its length.",
        ),
        (
            "An insertion targets an occupied queue with a single slot.",
            "A bounded queue has no spare room for the new item.",
        ),
    ),
}

ERRORS = (ValueError, TypeError, OverflowError, KeyError, IndexError)


def _complete_unsent(marker):
    jobs = graphlib.TopologicalSorter({marker: ()})
    jobs.prepare()
    jobs.done(marker)


def operations(name, marker):
    """Create two isolated operations with inert, lowercase inputs."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    n = len(marker)
    if name == "urlparse":
        return (
            lambda: urllib.parse.urlsplit("https://[" + marker),
            lambda: urllib.parse.urlsplit("https://" + marker + ":99999").port,
        )
    if name == "purepath":
        return (
            lambda: PurePosixPath(marker).with_name("folder/" + marker),
            lambda: PurePosixPath(marker).with_suffix(marker),
        )
    if name == "textwrap":
        return lambda: textwrap.wrap(marker, width=0), lambda: textwrap.shorten(
            marker, width=1
        )
    if name == "unicodedata":
        return (
            lambda: unicodedata.normalize("invalid-" + marker, marker),
            lambda: unicodedata.lookup("unknown-name-" + marker),
        )
    if name == "uuid":
        return lambda: uuid.UUID(bytes=marker.encode() + b"-" * 17), lambda: uuid.UUID(
            fields=(n,)
        )
    if name == "decimal":
        return (
            lambda: decimal.Decimal((2, (n % 10,), 0)),
            lambda: decimal.Decimal((0, (n + 10,), 0)),
        )
    if name == "fractions":
        return (
            lambda: fractions.Fraction(marker + "?"),
            lambda: fractions.Fraction(n, 2).limit_denominator(0),
        )
    if name == "array":
        return (
            lambda: array.array("B", [-n]),
            lambda: array.array("I").frombytes(
                marker.encode() * array.array("I").itemsize + b"!"
            ),
        )
    if name == "itertools":
        return lambda: itertools.islice(
            marker, 0, 1, 0
        ), lambda: itertools.permutations(marker, 1.5)
    if name == "statistics":
        return lambda: statistics.harmonic_mean([n, -n]), lambda: statistics.stdev([n])
    if name == "graphlib":
        return (
            lambda: graphlib.TopologicalSorter({marker: (marker,)}).prepare(),
            lambda: _complete_unsent(marker),
        )
    if name == "collections":
        return (
            lambda: collections.deque(marker, maxlen=-n),
            lambda: collections.deque(marker, maxlen=1).insert(0, marker),
        )
    raise KeyError(name)


def redact(name, raw):
    """Remove echoed marker values and instance identifiers from the native text."""
    if name == "purepath":
        return raw.partition(" '")[0]
    if name == "unicodedata":
        return raw.strip('"').partition(" '")[0]
    if name == "fractions":
        return raw.partition(" for Fraction:")[0]
    if name == "graphlib":
        if raw.startswith("('"):
            return raw[2:].partition("',")[0]
        return re.sub(r" '[a-z]+'", "", raw)
    return raw


def run(name, marker, reverse, strict):
    pair = operations(name, marker)
    for stage, op in enumerate(pair[::-1] if reverse else pair, start=1):
        try:
            op()
        except ERRORS as exc:
            if stage == 1 and not strict:
                continue
            raw = str(exc)
            return stage, type(exc).__name__, raw, redact(name, raw)
        raise ArithmeticError("Expected a native exception")
    raise ArithmeticError("Missing visible exception")


def validate(data):
    if data.dtype.kind != "U" or data.shape != (len(NAMES), 2, 2, 2, 8):
        raise ValueError("Unexpected diagnostic record layout")
    for i, j, rev, strict in np.ndindex(data.shape[:-1]):
        name, marker = NAMES[i], MARKERS[j]
        row = data[i, j, rev, strict]
        if tuple(row[:5]) != (
            name,
            marker,
            str(bool(rev)),
            str(bool(strict)),
            str(2 - strict),
        ):
            raise ValueError("Incorrect diagnostic source")
        klass, raw, clean = row[5:]
        if not klass or not clean or marker in clean or clean != redact(name, raw):
            raise ValueError("Incorrect diagnostic text")
    np.testing.assert_array_equal(data[:, :, 0, :, 5:], data[:, :, 1, ::-1, 5:])
    np.testing.assert_array_equal(data[:, 0, :, :, -1], data[:, 1, :, :, -1])
    messages = data[:, 0, 0, :, -1]
    if len(set(messages.flat)) != 2 * len(NAMES):
        raise ValueError("Non-unique diagnostic text")
    return messages


def collect():
    rows = [
        (name, marker, rev, strict, *run(name, marker, rev, strict))
        for name, marker, rev, strict in itertools.product(
            NAMES, MARKERS, (False, True), (False, True)
        )
    ]
    data = np.array(rows, dtype=str).reshape(len(NAMES), 2, 2, 2, 8)
    validate(data)
    return data
