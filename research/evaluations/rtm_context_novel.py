"""Independent pairs of native failures using only in-memory library operations."""

import bisect
import bz2
import difflib
import functools
import inspect
import io
import lzma
import math
import operator
import pprint
import random
import re
import tarfile

MARKERS = ("birch", "buttercup")
ERRORS = (AttributeError, OSError, TypeError, ValueError, tarfile.HeaderError)

NOTES = {
    "io": (
        (
            "Move a text cursor back one character relative to its position",
            "Request a backward step from the current offset in a text buffer",
        ),
        (
            "Resize an in-memory byte buffer to minus one byte",
            "Ask a binary stream to end one byte below zero",
        ),
    ),
    "functools": (
        (
            "Combine an empty sequence by addition without supplying a starting sum",
            "Fold a slice containing no letters using only an addition function",
        ),
        (
            "Create a method wrapper around a literal word",
            "Supply plain text as the method to bind",
        ),
    ),
    "operator": (
        (
            "Build a field accessor with a number identifying the field",
            "Request property lookup using a character count as the key",
        ),
        (
            "Construct a subscript accessor without supplying any indices",
            "Unpack an empty sequence of positions into an item selector",
        ),
    ),
    "bisect": (
        (
            "Search sorted letters starting below index zero",
            "Locate an insertion point using a negative lower bound",
        ),
        (
            "Add a letter in place to an immutable sorted string",
            "Request insertion directly into a word while preserving alphabetical sorting",
        ),
    ),
    "math": (
        (
            "Count arrangements by applying a factorial to a negative number",
            "Apply the descending product formula to a value below zero",
        ),
        (
            "Accurately add a finite number and both signs of infinity",
            "Include opposing infinite quantities in a floating point sum",
        ),
    ),
    "random": (
        (
            "Draw more letters than available without reusing positions",
            "Select distinct positions from a word one character too short",
        ),
        (
            "Give every possible draw a weight of zero",
            "Request weighted selection with no positive mass on any letter",
        ),
    ),
    "pprint": (
        (
            "Display a value with a nesting limit of zero",
            "Request a formatted representation allowing no levels of expansion",
        ),
        (
            "Render a value with zero columns available",
            "Format a word using a line budget of no characters",
        ),
    ),
    "bz2": (
        (
            "Try expanding ordinary lowercase letters as compressed bytes",
            "Send an uncompressed word directly to a binary decompressor",
        ),
        (
            "Compress a word using a strength setting of zero",
            "Set the encoder one step below its lowest compression setting",
        ),
    ),
    "lzma": (
        (
            "Request raw compressed output without specifying the transformation chain",
            "Encode bytes without a container or an explicit sequence of filters",
        ),
        (
            "Request a CRC32 checksum in the legacy standalone container",
            "Enable an integrity code when producing the older standalone encoding",
        ),
    ),
    "tarfile": (
        (
            "Parse an archive entry from a few letters without block padding",
            "Supply only a short filename as an entire archive metadata block",
        ),
        (
            "Parse a full archive block with only its filename filled",
            "Leave the validation field blank in a complete nonempty archive record",
        ),
    ),
    "inspect": (
        (
            "Declare a function input whose identifier ends with an exclamation mark",
            "Give a keyword argument a label ending in punctuation",
        ),
        (
            "Supply a fallback for the argument collecting extra positional values",
            "Assign a preset value to the tuple capturing surplus arguments",
        ),
    ),
    "difflib": (
        (
            "Ask for at most zero suggestions when comparing spellings",
            "Set the maximum number of similar words to zero",
        ),
        (
            "Require a similarity score of two for a spelling suggestion",
            "Accept only matches reaching two hundred percent similarity",
        ),
    ),
}

NAMES = tuple(NOTES)


def operations(name, marker):
    """Return isolated operations that fail without consulting external state."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    n = len(marker)
    if name == "io":
        return (
            lambda: io.StringIO(marker).seek(-1, 1),
            lambda: io.BytesIO(marker.encode()).truncate(-1),
        )
    if name == "functools":
        return (
            lambda: functools.reduce(operator.add, marker[:0]),
            lambda: functools.partialmethod(marker),
        )
    if name == "operator":
        return lambda: operator.attrgetter(n), lambda: operator.itemgetter(*marker[:0])
    if name == "bisect":
        letters = "".join(sorted(marker))
        return (
            lambda: bisect.bisect_left(letters, marker[0], lo=-n),
            lambda: bisect.insort(letters, marker[0]),
        )
    if name == "math":
        return (
            lambda: math.factorial(-n),
            lambda: math.fsum([n, math.inf, -math.inf]),
        )
    if name == "random":
        return (
            lambda: random.Random(n).sample(marker, n + 1),
            lambda: random.Random(n).choices(marker, weights=[0] * n),
        )
    if name == "pprint":
        return lambda: pprint.pformat(marker, depth=0), lambda: pprint.pformat(
            marker, width=0
        )
    if name == "bz2":
        return (
            lambda: bz2.decompress(marker.encode()),
            lambda: bz2.compress(marker.encode(), compresslevel=0),
        )
    if name == "lzma":
        return (
            lambda: lzma.compress(marker.encode(), format=lzma.FORMAT_RAW),
            lambda: lzma.compress(
                marker.encode(), format=lzma.FORMAT_ALONE, check=lzma.CHECK_CRC32
            ),
        )
    if name == "tarfile":
        label = marker[:64].encode()
        return (
            lambda: tarfile.TarInfo.frombuf(label, "ascii", "strict"),
            lambda: tarfile.TarInfo.frombuf(label.ljust(512, b"\0"), "ascii", "strict"),
        )
    if name == "inspect":
        return (
            lambda: inspect.Parameter(marker + "!", inspect.Parameter.KEYWORD_ONLY),
            lambda: inspect.Parameter(
                "entry_" + marker, inspect.Parameter.VAR_POSITIONAL, default=marker
            ),
        )
    if name == "difflib":
        return (
            lambda: difflib.get_close_matches(marker, [marker], n=0),
            lambda: difflib.get_close_matches(marker, [marker], cutoff=2),
        )
    raise KeyError(name)


def redact(name, raw):
    """Drop echoed input values while preserving the native diagnostic."""
    if name == "functools":
        return re.sub(r"^'[a-z]+' ", "", raw)
    if name == "inspect":
        return re.sub(r"^'[a-z]+!' ", "", raw)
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
