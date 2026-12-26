"""Twelve previously unused standard-library modules, with inert invalid inputs."""

import argparse
import asyncio
import atexit
import bdb
import codeop
import colorsys
import concurrent.futures
import cProfile
import curses.ascii
import fileinput
import getopt
import importlib.util
import re

MARKERS = ("hazel", "hawthorn")
ERRORS = (TypeError, ValueError, AttributeError, ImportError)
NOTES = {
    "argparse": (
        (
            "Give a help layout a column width written in letters",
            "Use text to set the width of command help",
        ),
        (
            "Declare a toggle using a binary option name",
            "Pass encoded bytes as the spelling of a boolean switch",
        ),
    ),
    "asyncio": (
        (
            "Set a negative participant count for a synchronization barrier",
            "Require fewer than zero tasks to meet at a barrier",
        ),
        (
            "Give a stream reader a negative line limit",
            "Set the maximum input line length below zero",
        ),
    ),
    "atexit": (
        (
            "Register a plain word as a shutdown callback",
            "Give the shutdown manager letters for the cleanup routine",
        ),
        (
            "Pass two entries together when removing a shutdown callback",
            "Request cancellation of two cleanup handlers in one call",
        ),
    ),
    "bdb": (
        (
            "Use a number for the collection of modules to skip",
            "Give the debugger an integer as its list of exclusions",
        ),
        (
            "Look up a debugging breakpoint with an empty identifier",
            "Leave the breakpoint number blank during lookup",
        ),
    ),
    "codeop": (
        (
            "Specify the interactive compilation mode with the full word expression",
            "Use a spelled out expression mode for a console fragment",
        ),
        (
            "Pass a list of lines to an interactive completeness check",
            "Submit console source as a collection of separate strings",
        ),
    ),
    "colorsys": (
        (
            "Use letters for red alongside numeric green and blue levels",
            "Convert three primary intensities with the red channel in text",
        ),
        (
            "Convert a textual hue with full saturation and brightness",
            "Supply letters for the hue when calculating primary color intensities",
        ),
    ),
    "concurrent": (
        (
            "Ask a task waiter to monitor an ordinary word",
            "Pass plain text in place of a pending task",
        ),
        (
            "Set a textual timeout for iterating over completed tasks",
            "Give the completion iterator a wait duration in letters",
        ),
    ),
    "cProfile": (
        (
            "Specify the profiler clock unit with a tuple",
            "Wrap the duration of each profiler tick in a tuple",
        ),
        (
            "Supply a word when fetching the captured call statistics",
            "Request profiler results with an extra text parameter",
        ),
    ),
    "curses": (
        (
            "Check a list of letters for alphabetic character status",
            "Classify a collection of words as a single letter",
        ),
        (
            "Apply a terminal meta modifier to a list of words",
            "Pass a collection of strings to the alternate key converter",
        ),
    ),
    "fileinput": (
        (
            "Request a write mode for an input iterator",
            "Configure a line reader for output only",
        ),
        (
            "Combine editing in place with a custom opening routine",
            "Supply an alternate opener when rewriting input in place",
        ),
    ),
    "getopt": (
        (
            "Use an integer as the specification of short switches",
            "Supply a number for the available single letter flags",
        ),
        (
            "Include an integer among the accepted long option names",
            "Describe a long command switch using a number",
        ),
    ),
    "importlib": (
        (
            "Resolve a relative module name without a package context",
            "Omit the surrounding package when resolving a nearby module",
        ),
        (
            "Look for a parent above a root package",
            "Move up a level while already at the package root",
        ),
    ),
}
NAMES = tuple(NOTES)


def operations(name, marker):
    """Fail during argument checks without launching tasks or opening any path."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    if name == "argparse":
        return (
            lambda: argparse.HelpFormatter(prog=marker, width=marker),
            lambda: argparse.BooleanOptionalAction([marker.encode()], dest=marker),
        )
    if name == "asyncio":
        return (
            lambda: asyncio.Barrier(-len(marker)),
            lambda: asyncio.StreamReader(limit=-len(marker)),
        )
    if name == "atexit":
        # Callable and arity checks fail before either callback list is touched.
        return lambda: atexit.register(marker), lambda: atexit.unregister(
            marker, marker
        )
    if name == "bdb":
        return lambda: bdb.Bdb(skip=len(marker)), lambda: bdb.Bdb().get_bpbynumber(
            marker[:0]
        )
    if name == "codeop":
        # No user-supplied source reaches the compiler.
        return (
            lambda: codeop.compile_command("0", filename=marker, symbol="expression"),
            lambda: codeop.compile_command([marker]),
        )
    if name == "colorsys":
        return lambda: colorsys.rgb_to_hsv(marker, 0, 1), lambda: colorsys.hsv_to_rgb(
            marker, 1, 1
        )
    if name == "concurrent":
        return (
            lambda: concurrent.futures.wait([marker]),
            lambda: next(concurrent.futures.as_completed([], timeout=marker)),
        )
    if name == "cProfile":
        return lambda: cProfile.Profile(
            timeunit=(marker,)
        ), lambda: cProfile.Profile().getstats(marker)
    if name == "curses":
        # Only pure character helpers are used. No terminal is initialized.
        return lambda: curses.ascii.isalpha([marker]), lambda: curses.ascii.alt(
            [marker]
        )
    if name == "fileinput":
        # Constructors validate the mode and hook before iteration can begin.
        return (
            lambda: fileinput.FileInput(files=(marker,), mode="w", encoding="utf8"),
            lambda: fileinput.FileInput(files=(marker,), inplace=True, openhook=str),
        )
    if name == "getopt":
        return (
            lambda: getopt.getopt(["-x"], len(marker)),
            lambda: getopt.getopt(["--mode"], "", longopts=[len(marker)]),
        )
    if name == "importlib":
        # Resolve names only. No module lookup or import takes place.
        return (
            lambda: importlib.util.resolve_name(".entry", marker[:0]),
            lambda: importlib.util.resolve_name(".." + marker, "example"),
        )
    raise KeyError(name)


def redact(name, raw):
    if name == "atexit":
        return raw.removeprefix("atexit.")
    if name == "fileinput":
        return raw.removeprefix("FileInput ")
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
