"""Twelve new pairs of in-memory argument and syntax diagnostics."""

import cmd
import copyreg
import dis
import doctest
import gc
import glob
import html
import io
import locale
import re
import stat
import time
import timeit
import warnings

MARKERS = ("larch", "hyacinth")
ERRORS = (TypeError, ValueError, AttributeError, OverflowError)
NOTES = {
    "copyreg": (
        (
            "Register a word as the procedure for decomposing text objects",
            "Use letters as the routine that prepares strings for reconstruction",
        ),
        (
            "Reserve extension number zero for a named object",
            "Give a serialization extension the numeric identifier zero",
        ),
    ),
    "dis": (
        (
            "Estimate stack growth for an instruction numbered below zero",
            "Pass a negative instruction number to the stack analyzer",
        ),
        (
            "Describe the branch outcome with a word when measuring stack depth",
            "Use text to indicate whether control follows a branch",
        ),
    ),
    "html": (
        (
            "Escape markup characters in a collection of unique words",
            "Send an unordered group of words to the markup escaper",
        ),
        (
            "Decode character references in a collection containing an ampersand",
            "Expand entity references across an unordered group of words",
        ),
    ),
    "warnings": (
        (
            "Supply the notice category as a word",
            "Give a notification routine letters for its classification",
        ),
        (
            "Restrict the notice filter to a negative source position",
            "Ignore notices at a source line numbered below zero",
        ),
    ),
    "gc": (
        (
            "Identify the tracked object generation with letters",
            "Request tracked objects by naming their age group in text",
        ),
        (
            "Request tracked objects in generation minus two",
            "Supply a negative age group when listing managed objects",
        ),
    ),
    "glob": (
        (
            "Translate a wildcard pattern wrapped in a list",
            "Pass a collection of patterns to the wildcard translator",
        ),
        (
            "Supply binary separators when translating a wildcard pattern",
            "Represent directory boundaries with encoded bytes in a text pattern",
        ),
    ),
    "locale": (
        (
            "Compare a word with a list using collation rules",
            "Sort a string relative to a collection of words",
        ),
        (
            "Generate a collation key for text ending in a zero byte",
            "Include a null terminator in the word prepared for sorting",
        ),
    ),
    "timeit": (
        (
            "Supply the benchmark workload as encoded bytes",
            "Give the benchmark runner a binary snippet to measure",
        ),
        (
            "Provide binary instructions for preparing a benchmark",
            "Put encoded bytes in the initialization portion of a benchmark",
        ),
    ),
    "doctest": (
        (
            "Place a digit immediately against the interactive prompt",
            "Omit the space separating a sample prompt from its expression",
        ),
        (
            "Annotate an interactive example with an unsupported testing directive",
            "Add an unrecognized behavior flag to a sample expression",
        ),
    ),
    "stat": (
        (
            "Extract permission bits from a number over one hundred bits wide",
            "Read access flags from an oversized numeric mode",
        ),
        (
            "Render symbolic permissions from a list containing a word",
            "Pass a collection of strings as the mode for display",
        ),
    ),
    "time": (
        (
            "Construct a calendar record with only eight fields",
            "Supply eight components to a broken down clock reading",
        ),
        (
            "Construct a calendar record with twelve fields",
            "Supply a dozen components to a broken down clock reading",
        ),
    ),
    "cmd": (
        (
            "Arrange a word and a number into display columns",
            "Include an integer among the entries for column layout",
        ),
        (
            "Submit a list containing a word as an interactive command",
            "Pass a collection of words to the command line parser",
        ),
    ),
}
NAMES = tuple(NOTES)


def operations(name, marker):
    """Each call fails during validation, before any requested work is performed."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    if name == "copyreg":
        return (
            lambda: copyreg.pickle(str, marker),
            lambda: copyreg.add_extension(marker, marker, 0),
        )
    if name == "dis":
        return (
            lambda: dis.stack_effect(-1, len(marker)),
            lambda: dis.stack_effect(dis.opmap["LOAD_CONST"], jump=marker),
        )
    if name == "html":
        return lambda: html.escape({marker}), lambda: html.unescape({"&", marker})
    if name == "warnings":
        return (
            lambda: warnings.warn(marker, category=marker),
            lambda: warnings.filterwarnings("ignore", lineno=-len(marker)),
        )
    if name == "gc":
        # Both generation arguments are invalid before any objects can be listed.
        return (
            lambda: gc.get_objects(generation=marker),
            lambda: gc.get_objects(generation=-2),
        )
    if name == "glob":
        return (
            lambda: glob.translate([marker]),
            lambda: glob.translate(marker, seps=[marker.encode()]),
        )
    if name == "locale":
        return (
            lambda: locale.strcoll(marker, [marker]),
            lambda: locale.strxfrm(marker + "\x00"),
        )
    if name == "timeit":
        return (
            lambda: timeit.Timer(stmt=marker.encode()),
            lambda: timeit.Timer(setup=marker.encode()),
        )
    if name == "doctest":
        return (
            lambda: doctest.DocTestParser().get_examples(marker + "\n>>>1"),
            lambda: doctest.DocTestParser().get_examples(
                marker + "\n>>> 1 # doctest: UNKNOWN"
            ),
        )
    if name == "stat":
        return (
            lambda: stat.S_IMODE((1 << 100) + len(marker)),
            lambda: stat.filemode([marker]),
        )
    if name == "time":
        return (
            lambda: time.struct_time((marker,) * 8),
            lambda: time.struct_time((marker,) * 12),
        )
    if name == "cmd":

        def shell():
            return cmd.Cmd(stdin=io.StringIO(), stdout=io.StringIO())

        return (
            lambda: shell().columnize([marker, 1]),
            lambda: shell().parseline([marker]),
        )
    raise KeyError(name)


def redact(name, raw):
    """Remove explicit module names while retaining the original diagnosis."""
    if name == "time":
        return raw.removeprefix("time.struct_time() ")
    if name == "doctest":
        return raw.replace("the doctest for", "the example for")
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
