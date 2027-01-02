"""Sixteen pairs of deterministic, short text transformations."""

import base64
import builtins
import html
import ntpath
import posixpath
import re
import string
import textwrap
import urllib.parse


def _call(public_name, fn, *args, **kwargs):
    parts = [repr(arg) for arg in args]
    parts.extend(f"{name}={value!r}" for name, value in kwargs.items())
    expression = f"{public_name}({', '.join(parts)})"
    return expression, fn(*args, **kwargs)


def _pair(left, right):
    call_a, value_a = left
    call_b, value_b = right
    if type(value_a) is not type(value_b) or value_a == value_b:
        raise ValueError("Expected different results of the same type")
    return call_a, call_b, repr(value_a), repr(value_b)


def entries() -> tuple[tuple[str, str, str, str], ...]:
    pattern = "$x{x}"
    return (
        _pair(
            _call("builtins.str.lower", builtins.str.lower, "RedFox"),
            _call("builtins.str.upper", builtins.str.upper, "RedFox"),
        ),
        _pair(
            _call("builtins.str.title", builtins.str.title, "sun-lit lake"),
            _call("string.capwords", string.capwords, "sun-lit lake"),
        ),
        _pair(
            _call("builtins.str.swapcase", builtins.str.swapcase, "SiLvEr"),
            _call("builtins.str.capitalize", builtins.str.capitalize, "SiLvEr"),
        ),
        _pair(
            _call("builtins.str.ljust", builtins.str.ljust, "oak", 7, "."),
            _call("builtins.str.center", builtins.str.center, "oak", 7, "."),
        ),
        _pair(
            _call("builtins.str.zfill", builtins.str.zfill, "-tag", 6),
            _call("builtins.str.rjust", builtins.str.rjust, "-tag", 6, "0"),
        ),
        _pair(
            _call(
                "builtins.str.removeprefix",
                builtins.str.removeprefix,
                "go-hop-go",
                "go-",
            ),
            _call(
                "builtins.str.removesuffix",
                builtins.str.removesuffix,
                "go-hop-go",
                "-go",
            ),
        ),
        _pair(
            _call("builtins.str.rstrip", builtins.str.rstrip, "xymintxy", "xy"),
            _call("builtins.str.strip", builtins.str.strip, "xymintxy", "xy"),
        ),
        _pair(
            _call("builtins.str.join", builtins.str.join, "-", "sun"),
            _call("builtins.str.replace", builtins.str.replace, "sun", "", "-"),
        ),
        _pair(
            _call("re.sub", re.sub, "a+", "X", "baabaa"),
            _call("builtins.str.replace", builtins.str.replace, "baabaa", "a", "X"),
        ),
        _pair(
            _call("urllib.parse.quote", urllib.parse.quote, "red fox"),
            _call("urllib.parse.quote_plus", urllib.parse.quote_plus, "red fox"),
        ),
        _pair(
            _call("html.escape", html.escape, "a&amp;b"),
            _call("html.unescape", html.unescape, "a&amp;b"),
        ),
        _pair(
            _call("posixpath.dirname", posixpath.dirname, "docs/img/logo"),
            _call("posixpath.basename", posixpath.basename, "docs/img/logo"),
        ),
        _pair(
            _call("ntpath.normpath", ntpath.normpath, "a/./b"),
            _call("posixpath.normpath", posixpath.normpath, "a/./b"),
        ),
        _pair(
            _call("textwrap.dedent", textwrap.dedent, "  hill"),
            _call("textwrap.indent", textwrap.indent, "  hill", ">"),
        ),
        _pair(
            _call("base64.b32encode", base64.b32encode, b"cat"),
            _call("base64.b64encode", base64.b64encode, b"cat"),
        ),
        _pair(
            _call("builtins.str.format", builtins.str.format, pattern, x="go"),
            (
                f"string.Template({pattern!r}).substitute(x='go')",
                string.Template(pattern).substitute(x="go"),
            ),
        ),
    )
