"""New pairs of standard-library diagnostics on inert values and memory buffers."""

import ast
import builtins
import copy
import io
import posixpath
import quopri
import re
import reprlib
import stringprep
import symtable
import traceback
import types
import unittest
import zipfile
import zoneinfo

MARKERS = ("birch", "buttercup")
ERRORS = (TypeError, ValueError, zipfile.BadZipFile)

NOTES = {
    "ast": (
        (
            "Ask a syntax tree printer to display an unparsed word",
            "Send plain source text directly to a node dumper",
        ),
        (
            "Request documentation from a single variable reference",
            "Look for a documentation string on an identifier node",
        ),
    ),
    "zipfile": (
        (
            "Give an archive entry a date in the early seventies",
            "Set the archived modification year to nineteen seventy two",
        ),
        (
            "Read an archive consisting entirely of ordinary lowercase letters",
            "Open a plain word as a compressed collection of entries",
        ),
    ),
    "copy": (
        (
            "Duplicate a read only view of a dictionary",
            "Make a shallow duplicate of a mapping protected against changes",
        ),
        (
            "Recursively duplicate a suspended generator of letters",
            "Deeply clone an iterator that yields characters on demand",
        ),
    ),
    "traceback": (
        (
            "Give the exception formatter a bare text message",
            "Format a failure report directly from a word",
        ),
        (
            "Supply an exception class and value without the associated stack",
            "Leave out the stack when passing the failure type and value separately",
        ),
    ),
    "reprlib": (
        (
            "Put a word in the character limit for abbreviated text",
            "Use letters to specify how much of a string to display",
        ),
        (
            "Set a negative cap on the list elements displayed",
            "Summarize a list with an item allowance below zero",
        ),
    ),
    "stringprep": (
        (
            "Check a whole word for an unassigned Unicode category",
            "Test several letters together for unassigned character status",
        ),
        (
            "Check a whole word for right to left directionality",
            "Classify the reading direction of several letters as one symbol",
        ),
    ),
    "zoneinfo": (
        (
            "Read a time zone database entry beginning with plain lowercase letters",
            "Replace the signature of a local time definition with a word",
        ),
        (
            "Put the letter Z in the time zone format revision field",
            "Use an alphabetic revision after a valid time zone signature",
        ),
    ),
    "quopri": (
        (
            "Pass Unicode text directly to a mail transfer encoder",
            "Start encoding an ordinary string without converting it to bytes",
        ),
        (
            "Send encoded mail bytes to a text output buffer",
            "Use a character stream to collect the binary encoding of a word",
        ),
    ),
    "posixpath": (
        (
            "Find a common directory for a rooted path and a relative path",
            "Compare locations with and without a leading slash for shared ancestry",
        ),
        (
            "Ask for the shared directory of an empty list",
            "Find a common location after removing all candidate paths",
        ),
    ),
    "builtins": (
        (
            "Construct a sequence of integers with zero spacing",
            "Request a numeric progression that advances by nothing",
        ),
        (
            "Round a word directly to the nearest integer",
            "Pass unconverted letters to a numeric rounding operation",
        ),
    ),
    "unittest": (
        (
            "Supply plain text as the entire collection of test cases",
            "Give the suite builder a single word as its list of checks",
        ),
        (
            "Add a test case class directly to a suite",
            "Register a case definition without constructing an instance",
        ),
    ),
    "symtable": (
        (
            "Name the parsing mode with the full word expression",
            "Request symbol analysis using a spelled out expression mode",
        ),
        (
            "Pass program text wrapped in a list to the symbol analyzer",
            "Submit a sequence of lines where the source itself is required",
        ),
    ),
}
NAMES = tuple(NOTES)


def _abbreviate(marker, text):
    formatter = reprlib.Repr()
    if text:
        formatter.maxstring = marker
        return formatter.repr(marker)
    formatter.maxlist = -1
    return formatter.repr([marker])


def operations(name, marker):
    """Keep all inputs local. Neither symbol analysis request passes argument validation."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    if name == "ast":
        return (
            lambda: ast.dump(marker),
            lambda: ast.get_docstring(ast.Name(id=marker, ctx=ast.Load())),
        )
    if name == "zipfile":
        return (
            lambda: zipfile.ZipInfo(marker, date_time=(1972, 1, 1, 0, 0, 0)),
            lambda: zipfile.ZipFile(io.BytesIO(marker.encode()), "r"),
        )
    if name == "copy":
        return (
            lambda: copy.copy(types.MappingProxyType({marker: 1})),
            lambda: copy.deepcopy(c for c in marker),
        )
    if name == "traceback":
        return (
            lambda: traceback.format_exception(marker),
            lambda: traceback.format_exception(ValueError, marker),
        )
    if name == "reprlib":
        return lambda: _abbreviate(marker, True), lambda: _abbreviate(marker, False)
    if name == "stringprep":
        word = marker * 2
        return lambda: stringprep.in_table_a1(word), lambda: stringprep.in_table_d1(
            word
        )
    if name == "zoneinfo":
        return (
            lambda: zoneinfo.ZoneInfo.from_file(io.BytesIO(marker.encode())),
            lambda: zoneinfo.ZoneInfo.from_file(io.BytesIO(b"TZifZ" + marker.encode())),
        )
    if name == "quopri":
        return (
            lambda: quopri.encodestring(marker),
            lambda: quopri.encode(io.BytesIO(marker.encode()), io.StringIO(), False),
        )
    if name == "posixpath":
        return (
            lambda: posixpath.commonpath([marker, "/" + marker]),
            lambda: posixpath.commonpath(list(marker[:0])),
        )
    if name == "builtins":
        return (
            lambda: builtins.range(0, len(marker), 0),
            lambda: builtins.round(marker),
        )
    if name == "unittest":
        return (
            lambda: unittest.TestSuite().addTests(marker),
            lambda: unittest.TestSuite().addTest(unittest.TestCase),
        )
    if name == "symtable":
        return (
            lambda: symtable.symtable(marker, "<memory>", "expression"),
            lambda: symtable.symtable([marker], "<memory>", "eval"),
        )
    raise KeyError(name)


def redact(name, raw):
    """Strip explicit library names without rewriting diagnostics."""
    if name == "symtable":
        return raw.removeprefix("symtable() ")
    if name == "ast":
        return raw.replace("AST", "[type]")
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
