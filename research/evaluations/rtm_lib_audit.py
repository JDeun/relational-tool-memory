"""Independently expand Julia registry metadata using half-open integer spans."""

import re
from bisect import bisect_left
from uuid import UUID

import tomllib

_FIELD = r"(?:0|[1-9][0-9]*)"
_STABLE = re.compile(rf"{_FIELD}\.{_FIELD}\.{_FIELD}")
_PREFIX = re.compile(r"v?([0-9]+(?:\.[0-9]+){0,2})")
_RADIX = 1 << 32
_END = _RADIX**3


def _block(text: str) -> tuple[int, int]:
    """An upper bound includes its entire final prefix, even across a carry."""
    text = text.strip()
    if text == "*":
        return 0, _END
    match = _PREFIX.fullmatch(text)
    if not match:
        raise ValueError("invalid registry bound")
    digits = match[1].split(".")
    index = 0
    for digit in digits:
        value = int(digit)
        if value >= _RADIX:
            raise ValueError("registry bound exceeds UInt32")
        index = index * _RADIX + value
    size = _RADIX ** (3 - len(digits))
    return index * size, (index + 1) * size


def _span(key: str) -> tuple[int, int]:
    left, dash, right = key.partition("-")
    first, limit = _block(left)
    if dash:
        limit = _block(right)[1]
    if first >= limit:
        raise ValueError("empty registry range")
    return first, limit


def _identity(raw: str) -> str:
    if not isinstance(raw, str):
        raise TypeError("expected a UUID string")
    value = str(UUID(raw))
    if raw.lower() != value:
        raise ValueError("expected a hyphenated UUID")
    return value


def audit(versions: bytes, deps: bytes) -> dict[tuple[int, int, int], tuple[str, ...]]:
    """Decode only stable, retained releases and explicit direct dependencies."""
    releases = {}
    for text, meta in tomllib.loads(versions.decode("utf-8")).items():
        if not _STABLE.fullmatch(text):
            continue
        if not isinstance(meta, dict) or not isinstance(
            meta.get("yanked", False), bool
        ):
            raise TypeError("invalid version metadata")
        if not meta.get("yanked", False):
            major, minor, patch = map(int, text.split("."))
            releases[_block(text)[0]] = (major, minor, patch)

    ordered = sorted(releases)
    declarations = {code: {} for code in ordered}
    for key, entries in tomllib.loads(deps.decode("utf-8")).items():
        if not isinstance(entries, dict):
            raise TypeError("expected a dependency table")
        lo, hi = _span(key)
        block = {name: _identity(value) for name, value in entries.items()}
        for code in ordered[bisect_left(ordered, lo) : bisect_left(ordered, hi)]:
            unique = declarations[code]
            if unique.keys() & block.keys():
                raise ValueError("overlapping declarations of the same name")
            unique.update(block)

    result = {}
    for code, entries in declarations.items():
        entries.pop("julia", None)
        result[releases[code]] = tuple(sorted(set(entries.values())))
    return result
