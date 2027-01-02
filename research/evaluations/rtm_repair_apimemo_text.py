"""R7435. Three independent calls per pair of deterministic text operations."""

import base64
import html
import ntpath
import posixpath
import re
import string
import textwrap
import urllib.parse


def _pair(names, functions, past, probe, request):
    left, right = functions
    rows = []
    for args in (past, probe, request):
        a, b = left(*args), right(*args)
        if type(a) is not type(b) or a == b:
            raise ValueError("Expected two distinct outcomes of the same type")
        rows.append((repr(args), repr(a), repr(b)))
    return (*names, *rows)


def entries() -> tuple:
    """Keep function names separate from the shared, printable argument tuples."""
    return (
        _pair(
            ("str.lower", "str.upper"),
            (str.lower, str.upper),
            ("Sunset",),
            ("Coral",),
            ("Walnut",),
        ),
        _pair(
            ("str.title", "string.capwords"),
            (str.title, string.capwords),
            ("sky-blue",),
            ("tea-pot",),
            ("rain-coat",),
        ),
        _pair(
            ("str.lstrip", "str.rstrip"),
            (str.lstrip, str.rstrip),
            ("..pond..", "."),
            ("++tulip++", "+"),
            ("**haze**", "*"),
        ),
        _pair(
            ("str.removeprefix", "str.removesuffix"),
            (str.removeprefix, str.removesuffix),
            ("re-bag-re", "re"),
            ("#sand#", "#"),
            ("oak:oak", "oak"),
        ),
        _pair(
            ("str.split", "str.rsplit"),
            (str.split, str.rsplit),
            ("a:b:c", ":", 1),
            ("up.down.go", ".", 1),
            ("x/y/z/w", "/", 1),
        ),
        _pair(
            ("str.partition", "str.rpartition"),
            (str.partition, str.rpartition),
            ("k|l|m", "|"),
            ("q-r-s", "-"),
            ("u+v+w", "+"),
        ),
        _pair(
            ("str.center", "str.rjust"),
            (str.center, str.rjust),
            ("bay", 7, "."),
            ("leaf", 6, "-"),
            ("ray", 9, "+"),
        ),
        _pair(
            ("re.sub digit runs with #", "re.sub each digit with #"),
            (lambda s: re.sub("[0-9]+", "#", s), lambda s: re.sub("[0-9]", "#", s)),
            ("ab123c",),
            ("6red77",),
            ("88k99",),
        ),
        _pair(
            ("str.replace first", "str.replace all"),
            (lambda s, a, b: s.replace(a, b, 1), str.replace),
            ("a-a-a", "a", "b"),
            ("cocoa", "o", "u"),
            ("p.q.r", ".", ":"),
        ),
        _pair(
            ("posixpath.dirname", "posixpath.basename"),
            (posixpath.dirname, posixpath.basename),
            ("box/red.csv",),
            ("log/tea.md",),
            ("img/fir.png",),
        ),
        _pair(
            ("posixpath.normpath", "ntpath.normpath"),
            (posixpath.normpath, ntpath.normpath),
            ("src/./lib",),
            ("p/q/../r",),
            ("ui//icon",),
        ),
        _pair(
            ("urllib.parse.unquote", "urllib.parse.unquote_plus"),
            (urllib.parse.unquote, urllib.parse.unquote_plus),
            ("red+rose%21",),
            ("tea+cup%3F",),
            ("cold+air%2B",),
        ),
        _pair(
            ("html.escape", "html.unescape"),
            (html.escape, html.unescape),
            ("a&lt;b",),
            ("x&gt;y",),
            ("m&amp;n",),
        ),
        _pair(
            ("base64.b32encode", "base64.b64encode"),
            (base64.b32encode, base64.b64encode),
            (b"foo",),
            (b"abc",),
            (b"bar",),
        ),
        _pair(
            ("textwrap.dedent", "textwrap.indent with '> '"),
            (textwrap.dedent, lambda s: textwrap.indent(s, "> ")),
            ("  cove",),
            ("  cloud",),
            ("  tide",),
        ),
        _pair(
            ("re.findall uppercase", "re.findall lowercase"),
            (lambda s: re.findall("[A-Z]", s), lambda s: re.findall("[a-z]", s)),
            ("AbCdE",),
            ("pQrSt",),
            ("TuVxY",),
        ),
    )
