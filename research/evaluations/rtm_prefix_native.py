"""Independent standard library failures on local values and memory buffers."""

import calendar
import cmath
import codecs
import contextvars
import fnmatch
import gettext
import gzip
import heapq
import io
import ntpath
import queue
import re
import sched
import threading

MARKERS = ("birch", "buttercup")
ERRORS = (ValueError, TypeError, OverflowError, IndexError, OSError, EOFError)
NOTES = {
    "cmath": (
        (
            "Evaluate the complex logarithm at the origin",
            "Take the natural logarithm of a complex value with zero magnitude",
        ),
        (
            "Exponentiate a complex number whose real component exceeds one thousand",
            "Raise Euler's number to an extremely large positive real power",
        ),
    ),
    "calendar": (
        (
            "Look up the number of days in month zero",
            "Ask for a calendar span using a month below January",
        ),
        (
            "Convert just a year month and day to universal epoch seconds",
            "Supply a date tuple missing all three clock components",
        ),
    ),
    "queue": (
        (
            "Wait for an item with a negative time allowance",
            "Request a blocking retrieval with a deadline interval below zero",
        ),
        (
            "Acknowledge work on a collection that never received a task",
            "Report completion even though no jobs were submitted",
        ),
    ),
    "sched": (
        (
            "Cancel an event that was never scheduled",
            "Remove a named appointment from an empty agenda",
        ),
        (
            "Request a callback after a delay expressed as a word",
            "Supply letters as the interval from a numeric clock reading",
        ),
    ),
    "heapq": (
        (
            "Pop the minimum element from an empty priority structure",
            "Retrieve the smallest item when no entries remain",
        ),
        (
            "Push a word beside an integer in a priority structure",
            "Insert text where priority comparisons involve a numeric entry",
        ),
    ),
    "codecs": (
        (
            "Encode letters using an empty character translation table",
            "Convert text to bytes without any assigned character codes",
        ),
        (
            "Decode a little endian Unicode buffer ending in a stray byte",
            "Supply half of the final sixteen bit unit to the decoder",
        ),
    ),
    "gzip": (
        (
            "Use a lowercase letter as the algorithm identifier in compressed data",
            "Set the compression selector to an alphabetic byte",
        ),
        (
            "Read a compressed header cut short after five bytes",
            "Stop the encoded stream partway through its introductory metadata",
        ),
    ),
    "gettext": (
        (
            "Load ordinary lowercase text as a compiled translation catalog",
            "Start a binary language dictionary with an alphabetic word",
        ),
        (
            "Read a translation catalog declaring major revision nine",
            "Use a recognized catalog signature followed by an unsupported revision",
        ),
    ),
    "ntpath": (
        (
            "Find a shared folder across two distinct Windows volumes",
            "Compute a common parent for locations on different drive letters",
        ),
        (
            "Append a text folder name to a binary drive prefix",
            "Join a byte sequence with a Unicode path segment",
        ),
    ),
    "contextvars": (
        (
            "Restore a context variable using a word as the rollback handle",
            "Pass ordinary text in place of a saved reset receipt",
        ),
        (
            "Look up a context entry by its name alone",
            "Ask the execution context for a value using a string key",
        ),
    ),
    "threading": (
        (
            "Create a permit counter with a negative starting balance",
            "Initialize a concurrency limit below zero",
        ),
        (
            "Return a permit to an already full bounded counter",
            "Release a resource slot without any prior acquisition",
        ),
    ),
    "fnmatch": (
        (
            "Match a binary filename against a textual wildcard expression",
            "Apply a Unicode pattern to a name represented as raw bytes",
        ),
        (
            "Match a textual filename against a binary wildcard expression",
            "Supply encoded pattern bytes alongside a Unicode name",
        ),
    ),
}

NAMES = tuple(NOTES)


def _agenda():
    # Neither a system clock nor a delay callback is used.
    return sched.scheduler(timefunc=lambda: 0, delayfunc=lambda _: None)


def operations(name, marker):
    """Return two independent calls using no files, threads or external clock."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    n = len(marker)
    if name == "cmath":
        return (
            lambda: cmath.log(complex(marker.count("0"))),
            lambda: cmath.exp(complex(1000 + n)),
        )
    if name == "calendar":
        return (
            lambda: calendar.monthrange(2000 + n % 100, 0),
            lambda: calendar.timegm((2000 + n % 100, 1, 1)),
        )
    if name == "queue":
        return (
            lambda: queue.Queue(maxsize=n).get(timeout=-1),
            lambda: queue.Queue(maxsize=n).task_done(),
        )
    if name == "sched":
        return (
            lambda: _agenda().cancel(marker),
            lambda: _agenda().enter(marker, 0, lambda: None),
        )
    if name == "heapq":
        return lambda: heapq.heappop(list(marker[:0])), lambda: heapq.heappush(
            [n], marker
        )
    if name == "codecs":
        return (
            lambda: codecs.charmap_encode(marker, "strict", {}),
            lambda: codecs.utf_16_le_decode(
                marker.encode("utf-16-le") + b"\x01", "strict", True
            ),
        )
    if name == "gzip":
        return (
            lambda: gzip.decompress(b"\x1f\x8b" + marker.encode().ljust(8, b"\0")),
            lambda: gzip.decompress(b"\x1f\x8b\x08" + (marker * 2)[:2].encode()),
        )
    if name == "gettext":
        signature = b"\xde\x12\x04\x95"
        revision = (9 << 16).to_bytes(4, "little")
        text = marker.encode().ljust(20, b"\0")
        return (
            lambda: gettext.GNUTranslations(io.BytesIO(text)),
            lambda: gettext.GNUTranslations(io.BytesIO(signature + revision + text)),
        )
    if name == "ntpath":
        return (
            lambda: ntpath.commonpath(["C:/" + marker, "D:/" + marker]),
            lambda: ntpath.join(b"C:", marker),
        )
    if name == "contextvars":
        return (
            lambda: contextvars.ContextVar(marker).reset(marker),
            lambda: contextvars.Context().get(marker),
        )
    if name == "threading":
        return (
            lambda: threading.Semaphore(-n),
            lambda: threading.BoundedSemaphore(n).release(),
        )
    if name == "fnmatch":
        return (
            lambda: fnmatch.fnmatchcase(marker.encode(), "*" + marker),
            lambda: fnmatch.fnmatchcase(marker, b"*" + marker.encode()),
        )
    raise KeyError(name)


def redact(name, raw):
    """Strip offset, input echoes and empty resource names."""
    if name == "codecs":
        return raw.partition(": ")[-1]
    if name == "gettext":
        return raw.removeprefix("[Errno 0] ").removesuffix(": ''")
    if name == "contextvars":
        return re.sub(r", got '[a-z]+'$", "", raw)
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
