"""Second reliance set. Isolated argument checks on inert, in-memory values."""

import keyword
import numbers
import optparse
import pstats
import re
import shelve
import sys
import tabnanny
import token
import tracemalloc
from encodings import utf_32_le
from wsgiref.headers import Headers
from xmlrpc.client import dumps

MARKERS = ("hazel", "hawthorn")
ERRORS = (
    TypeError,
    ValueError,
    AttributeError,
    OverflowError,
    optparse.OptionError,
    tabnanny.NannyNag,
)
NOTES = {
    "pstats": (
        (
            "Choose an invented column for sorting performance measurements",
            "Request a profile ranking using an unknown field label",
        ),
        (
            "Format a list of words as a duration in a performance report",
            "Put a collection of labels in the elapsed seconds column",
        ),
    ),
    "token": (
        (
            "Classify a list of labels as a terminal symbol",
            "Check whether a collection of words represents a grammar terminal",
        ),
        (
            "Test encoded bytes for membership among nonterminal symbols",
            "Check a binary word against the threshold for grammar productions",
        ),
    ),
    "tracemalloc": (
        (
            "Group an empty allocation snapshot by an invented category",
            "Choose an unknown grouping field for memory usage statistics",
        ),
        (
            "Request cumulative allocation totals grouped by complete call stacks",
            "Combine stack frame totals while grouping by entire tracebacks",
        ),
    ),
    "tabnanny": (
        (
            "Mark the start of a nested block with no leading whitespace",
            "Declare increased indentation while leaving the line at the left margin",
        ),
        (
            "Indent a continuation statement one space inside a two space block",
            "Use one leading space where a sibling statement requires two",
        ),
    ),
    "optparse": (
        (
            "Define a long option using just one leading dash",
            "Introduce a multiletter switch with the prefix for a short flag",
        ),
        (
            "Assign an invented action to a valid long flag",
            "Specify an unknown behavior for a correctly spelled switch",
        ),
    ),
    "sys": (
        (
            "Request string interning for a list containing a word",
            "Pass a collection of text values to the shared string pool",
        ),
        (
            "Construct a floating point limits record from six entries",
            "Provide six fields for the interpreter record describing floating point arithmetic",
        ),
    ),
    "numbers": (
        (
            "Pass a word to the root numeric class constructor",
            "Supply a text argument when creating the most general numeric object",
        ),
        (
            "Instantiate the abstract complex arithmetic interface directly",
            "Create a complex numeric object without implementing its required methods",
        ),
    ),
    "xmlrpc": (
        (
            "Serialize a positive integer wider than forty bits",
            "Encode a procedure argument far beyond the signed integer limit",
        ),
        (
            "Serialize a procedure argument dictionary with a numeric key",
            "Encode a record whose field label is the length of a word",
        ),
    ),
    "keyword": (
        (
            "Check a dictionary for membership among reserved language words",
            "Submit a mapping as a candidate for a reserved spelling",
        ),
        (
            "Check a mutable byte buffer against context dependent language words",
            "Use an editable sequence of bytes as a contextual reserved word",
        ),
    ),
    "encodings": (
        (
            "Decode a four byte character above the maximum Unicode value",
            "Read a character numbered exactly one beyond the Unicode limit",
        ),
        (
            "Decode a standalone high surrogate as a full four byte character",
            "Use a reserved surrogate value as an independent Unicode scalar",
        ),
    ),
    "shelve": (
        (
            "Look up a stored value with a set as the key",
            "Use an unordered collection of words as a storage identifier",
        ),
        (
            "Iterate over a backing dictionary whose keys are already text",
            "List stored names from a mapping holding strings where bytes belong",
        ),
    ),
    "wsgiref": (
        (
            "Supply header fields as a tuple of words",
            "Initialize a header collection with an immutable sequence of text",
        ),
        (
            "Look up a header by a numeric field name",
            "Use a character count as the label for a header search",
        ),
    ),
}
NAMES = tuple(NOTES)


def _inconsistent(marker):
    tabnanny.process_tokens(
        [
            (token.INDENT, "  ", (1, 0), (1, 2), marker),
            (token.NEWLINE, "\n", (1, 2), (1, 3), marker),
            (token.NAME, marker, (2, 1), (2, len(marker) + 1), " " + marker),
        ]
    )


def operations(name, marker):
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    if name == "pstats":
        return lambda: pstats.SortKey("invalid-" + marker), lambda: pstats.f8([marker])
    if name == "token":
        return lambda: token.ISTERMINAL([marker]), lambda: token.ISNONTERMINAL(
            marker.encode()
        )
    if name == "tracemalloc":
        # Local snapshots have no traces. The interpreter tracer is never started.
        return (
            lambda: tracemalloc.Snapshot([], len(marker)).statistics(
                "unsupported-" + marker
            ),
            lambda: tracemalloc.Snapshot([], len(marker)).statistics(
                "traceback", cumulative=True
            ),
        )
    if name == "tabnanny":
        return (
            lambda: tabnanny.process_tokens(
                [(token.INDENT, "", (2, 0), (2, 0), marker)]
            ),
            lambda: _inconsistent(marker),
        )
    if name == "optparse":
        return (
            lambda: optparse.Option("-" + marker * 2),
            lambda: optparse.Option("--" + marker * 2, action="unknown-" + marker),
        )
    if name == "sys":
        return lambda: sys.intern([marker]), lambda: type(sys.float_info)((marker,) * 6)
    if name == "numbers":
        return lambda: numbers.Number(marker), lambda: numbers.Complex()
    if name == "xmlrpc":
        # Only the in-memory serializer is used. No transport is constructed.
        return lambda: dumps((2**50 + len(marker),)), lambda: dumps(
            ({len(marker): marker},)
        )
    if name == "keyword":
        return (
            lambda: keyword.iskeyword({marker: 1}),
            lambda: keyword.issoftkeyword(bytearray(marker.encode())),
        )
    if name == "encodings":
        return (
            lambda: utf_32_le.decode(b"\x00\x00\x11\x00" + marker.encode()),
            lambda: utf_32_le.decode(b"\x00\xd8\x00\x00" + marker.encode()),
        )
    if name == "shelve":
        # Only dictionary key conversion, with no file-backed store or value reads.
        return (
            lambda: shelve.Shelf({}).get({marker}),
            lambda: next(iter(shelve.Shelf({marker: b""}))),
        )
    if name == "wsgiref":
        return lambda: Headers((marker,)), lambda: Headers([(marker, marker)]).get(
            len(marker)
        )
    raise KeyError(name)


def redact(name, raw):
    if name == "pstats":
        return re.sub(r"^'invalid-[a-z]+' ", "", raw)
    if name == "tracemalloc":
        return re.sub(r": 'unsupported-[a-z]+'$", "", raw)
    if name == "tabnanny":
        return raw.partition(", '")[2].partition("', ")[0]
    if name == "optparse":
        text = re.sub(r"^option --[a-z]+: ", "", raw)
        return re.sub(r" '-[a-z]+'|: 'unknown-[a-z]+'$", "", text)
    if name == "sys":
        return raw.removeprefix("sys.")
    if name == "numbers":
        return raw.partition(" for abstract methods ")[0]
    if name == "encodings":
        return raw.partition(": ")[2]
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
