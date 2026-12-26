"""Independent in-memory diagnostics for a new set of standard library modules."""

import abc
import contextlib
import dataclasses
import enum
import io
import logging
import plistlib
import re
import tokenize
import types
import typing
import wave
import weakref
from email.message import EmailMessage, Message

MARKERS = ("birch", "buttercup")
ERRORS = (RuntimeError, TypeError, ValueError, tokenize.TokenError, wave.Error)
NOTES = {
    "wave": (
        (
            "Decode audio with a lowercase word replacing the container signature",
            "Use an invented four letter prefix on a sound recording",
        ),
        (
            "Read an audio container containing only a padding block",
            "Decode a valid envelope with filler in place of sound and settings",
        ),
    ),
    "weakref": (
        (
            "Track a plain string without keeping it alive",
            "Request a nonowning pointer directly to a text value",
        ),
        (
            "Use a literal word as the callback belonging to an instance",
            "Track text where an operation attached to an object is expected",
        ),
    ),
    "types": (
        (
            "Wrap a list in a read only dictionary view",
            "Request a live view of key value pairs from a sequence",
        ),
        (
            "Bind a function to an absent receiver",
            "Create a method with a null object as its owner",
        ),
    ),
    "dataclasses": (
        (
            "Specify both a preset value and a function supplying it",
            "Give a field a literal fallback alongside a fallback constructor",
        ),
        (
            "Convert ordinary text into a dictionary of declared fields",
            "Ask a record serializer to extract named attributes from a word",
        ),
    ),
    "contextlib": (
        (
            "Enter a managed block whose setup iterator finishes immediately",
            "Request a managed resource from an iterator producing no items",
        ),
        (
            "Exit a managed block whose iterator offers another resource",
            "Resume a resource provider that produces two values during one visit",
        ),
    ),
    "enum": (
        (
            "Reuse a symbolic constant name with a different numeric value",
            "Declare two entries under an identical label in a constant set",
        ),
        (
            "Surround a symbolic constant name with one underscore on each side",
            "Give a member a label starting and ending with single underscores",
        ),
    ),
    "logging": (
        (
            "Supply a plain word as a percent substitution template",
            "Configure a log line with no placeholders for record fields",
        ),
        (
            "Choose an exclamation mark as the template syntax selector",
            "Request a message formatter using punctuation outside the supported conventions",
        ),
    ),
    "plistlib": (
        (
            "Encode a property dictionary indexed by a number",
            "Serialize a settings table using a character count as its key",
        ),
        (
            "Store a literal nonprinting code point inside a text setting",
            "Encode a property value containing the start of heading character",
        ),
    ),
    "tokenize": (
        (
            "Scan a function call ending immediately after its opening parenthesis",
            "Split source text into tokens with an unclosed argument list",
        ),
        (
            "Scan three quotation marks followed by letters and no closing delimiter",
            "Tokenize an unfinished triple quoted literal",
        ),
    ),
    "typing": (
        (
            "Restrict a generic parameter to a list containing just one alternative",
            "Declare a type variable with only one permitted concrete choice",
        ),
        (
            "Request covariance and contravariance together for a generic parameter",
            "Allow a type variable to vary in both directions simultaneously",
        ),
    ),
    "abc": (
        (
            "Register a plain word as a virtual subclass",
            "Use a text value as an implementation of an abstract interface",
        ),
        (
            "Register the universal base as a virtual descendant of its descendant",
            "Ask a derived interface to treat its own ancestor as a subclass",
        ),
    ),
    "email": (
        (
            "Assign two separate subject lines to one mail message",
            "Add another title header to a letter already carrying one",
        ),
        (
            "Attach a nested letter directly to an existing plain text body",
            "Append a message to a body initialized as a single string",
        ),
    ),
}
NAMES = tuple(NOTES)


def _audio(marker, filler):
    data = marker.encode("ascii")
    if filler:
        body = b"WAVEJUNK" + len(data).to_bytes(4, "little") + data
        body += b"\0" * (len(data) % 2)
        signature = b"RIFF"
    else:
        body = b"WAVE"
        signature = (data * 4)[:4]
    wave.Wave_read(io.BytesIO(signature + len(body).to_bytes(4, "little") + body))


@contextlib.contextmanager
def _provider(marker, count):
    yield from (marker,) * count


def _visit(marker, count):
    with _provider(marker, count):
        pass


def _duplicate_subject(marker):
    letter = EmailMessage()
    letter["Subject"] = marker
    letter["Subject"] = marker


def _attach_to_text(marker):
    letter = Message()
    letter.set_payload(marker)
    letter.attach(Message())


def operations(name, marker):
    """Build isolated calls without opening resources or executing input text."""
    if not isinstance(marker, str) or not re.fullmatch("[a-z]+", marker):
        raise ValueError("Expected nonempty lowercase ASCII letters")
    if name == "wave":
        return lambda: _audio(marker, False), lambda: _audio(marker, True)
    if name == "weakref":
        return lambda: weakref.ref(marker), lambda: weakref.WeakMethod(marker)
    if name == "types":
        return (
            lambda: types.MappingProxyType([marker]),
            lambda: types.MethodType(marker.upper, None),
        )
    if name == "dataclasses":
        return (
            lambda: dataclasses.field(default=marker, default_factory=str),
            lambda: dataclasses.asdict(marker),
        )
    if name == "contextlib":
        return lambda: _visit(marker, 0), lambda: _visit(marker, 2)
    if name == "enum":
        label = "entry" + marker
        return (
            lambda: enum.Enum("State", [(label, 77), (label, 9)], module=__name__),
            lambda: enum.Enum("State", ["_" + label + "_"], module=__name__),
        )
    if name == "logging":
        return (
            lambda: logging.Formatter(marker, style="%"),
            lambda: logging.Formatter(marker, style="!"),
        )
    if name == "plistlib":
        return (
            lambda: plistlib.dumps({len(marker): marker}),
            lambda: plistlib.dumps({"word": marker + "\x01"}),
        )
    if name == "tokenize":
        return (
            lambda: list(tokenize.generate_tokens(io.StringIO(marker + "(").readline)),
            lambda: list(
                tokenize.generate_tokens(io.StringIO('"""' + marker).readline)
            ),
        )
    if name == "typing":
        return (
            lambda: typing.TypeVar(marker, int),
            lambda: typing.TypeVar(marker, covariant=True, contravariant=True),
        )
    if name == "abc":
        return (
            lambda: abc.ABCMeta(marker, (), {}).register(marker),
            lambda: abc.ABCMeta(marker, (), {}).register(object),
        )
    if name == "email":
        return lambda: _duplicate_subject(marker), lambda: _attach_to_text(marker)
    raise KeyError(name)


def redact(name, raw):
    """Remove echoed words and line locations, retaining native diagnostic wording."""
    if name == "enum":
        raw = re.sub(r"^'[a-z]+' ", "", raw)
        return re.sub(r", such as '_[a-z]+_',", "", raw).removesuffix(
            " for future Enum use"
        )
    if name == "logging":
        return re.sub(r" '[a-z]+'", "", raw)
    if name == "tokenize":
        return raw[2:].partition("', (")[0] if raw.startswith("('") else raw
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
