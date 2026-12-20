"""Three real text transformations and independent witnesses of their order."""

import html
import unicodedata
from itertools import permutations
from numbers import Integral
from urllib.parse import quote, unquote

STAGES = ("N", "U", "H")
ORDERS = tuple(permutations(STAGES))
PAIRS = (("U", "N"), ("H", "N"), ("U", "H"))


def apply(order, text, bypass=None):
    """Run a complete permutation, optionally bypassing one named stage."""
    order = tuple(order)
    if order not in ORDERS:
        raise ValueError("order must be a permutation of N, U, H")
    if bypass is not None and bypass not in STAGES:
        raise ValueError("bypass must name a single stage")
    if not isinstance(text, str):
        raise TypeError("text must be a string")
    for stage in order:
        if stage == bypass:
            continue
        if stage == "N":
            text = unicodedata.normalize("NFKC", text)
        elif stage == "U":
            text = unquote(text)
        else:
            text = html.unescape(text)
    return text


def _fullwidth(ch):
    if not isinstance(ch, str) or len(ch) != 1 or not ch.isascii() or not ch.isalnum():
        raise ValueError("expected one ASCII letter or digit")
    return chr(ord(ch) + 0xFEE0)


def parts(ch):
    """Return the three input witnesses in PAIRS order."""
    wide = _fullwidth(ch)
    return (
        quote(wide, safe=""),
        f"&#x{ord(wide):X};",
        quote(f"&#x{ord(ch):X};", safe=""),
    )


def options(ch):
    """Assemble (later, earlier) output alternatives without running the pipeline."""
    wide = _fullwidth(ch)
    return (wide, ch), (wide, ch), (f"&#x{ord(ch):X};", ch)


def decode(ch, outputs):
    """Read only the final strings, returning one precedence bit per pair."""
    if isinstance(outputs, str):
        raise TypeError("expected three separate output strings")
    outputs = tuple(outputs)
    if len(outputs) != len(PAIRS) or not all(isinstance(x, str) for x in outputs):
        raise ValueError("expected three output strings")
    return tuple(
        choices.index(output)
        for choices, output in zip(options(ch), outputs, strict=True)
    )


def probe(order, ch, pair_index):
    """Bypass exactly the irrelevant third stage for a single witness."""
    if (
        isinstance(pair_index, bool)
        or not isinstance(pair_index, Integral)
        or not 0 <= pair_index < len(PAIRS)
    ):
        raise ValueError("pair index must be 0, 1 or 2")
    pair = PAIRS[pair_index]
    bypass = next(stage for stage in STAGES if stage not in pair)
    source = parts(ch)[pair_index]
    return source, apply(order, source, bypass=bypass)
