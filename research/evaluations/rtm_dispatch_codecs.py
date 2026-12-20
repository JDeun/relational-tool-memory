"""Two explicitly selected wire formats for each of four in-memory tools."""

import csv
import io
import json
import re
import struct
import zlib
from datetime import date, datetime
from itertools import permutations
from numbers import Integral

FAMILIES = ("zlib", "csv", "struct", "datetime")
_WINDOWS = (zlib.MAX_WBITS, -zlib.MAX_WBITS)
_DELIMITERS = (",", ";")
_PACK = (struct.Struct(">3H"), struct.Struct("<3H"))
_DATES = ("%d/%m/%y", "%m/%y/%d")
_CALENDAR = tuple(permutations(range(1, 13), 3))


def _index(value, bound):
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or not 0 <= value < bound
    ):
        raise ValueError(f"Expected an integer from 0 through {bound - 1}")
    return int(value)


def _family(family):
    if not isinstance(family, str) or family not in FAMILIES:
        raise ValueError("Unknown codec family")


def record(family: str, n: int) -> tuple[str, ...]:
    """Produce a logical record without consulting either codec version."""
    _family(family)
    n = _index(n, 32)
    if family == "zlib":
        return f"parcel-{n + 1:03d}", f"depot-{1 + n % 7}", f"{20 + 3 * n} kg"
    if family == "csv":
        return (
            f"order {n + 1:03d}",
            f'bay "{1 + n % 6}", north',
            f"box {n + 7}; fragile",
        )
    if family == "struct":
        return str(n + 1), str(701 + n * 37), str(40000 + n * 13)
    # Sample the distinct triples across the calendar instead of fixing one day.
    day, month, year = _CALENDAR[(19 + n * 37) % len(_CALENDAR)]
    return str(day), str(month), str(2000 + year)


def _fields(value):
    if (
        not isinstance(value, tuple)
        or len(value) != 3
        or not all(isinstance(s, str) for s in value)
    ):
        raise ValueError("Expected a tuple of three text fields")
    return value


def _numbers(value):
    if not all(re.fullmatch(r"0|[1-9][0-9]*", s) for s in value):
        raise ValueError("Expected canonical unsigned decimal fields")
    return tuple(map(int, value))


def encode(family: str, version: int, value: tuple[str, ...]) -> bytes:
    """Encode one logical record, using unpadded decimal strings for numeric fields."""
    _family(family)
    v = _index(version, 2)
    value = _fields(value)
    if family == "zlib":
        raw = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
            "utf-8"
        )
        return zlib.compress(raw, wbits=_WINDOWS[v])
    if family == "csv":
        buf = io.StringIO(newline="")
        csv.writer(buf, delimiter=_DELIMITERS[v], quoting=csv.QUOTE_ALL).writerow(value)
        return buf.getvalue().encode("utf-8")
    numbers = _numbers(value)
    if family == "struct":
        if max(numbers) > 65535:
            raise ValueError("Unsigned short outside the wire range")
        ordered = numbers[1:] + numbers[:1] if v else numbers
        return _PACK[v].pack(*ordered)
    day, month, year = numbers
    if not 1969 <= year <= 2068 or day > 31 or month > 12:
        raise ValueError("Date outside the two-digit-year wire range")
    return date(year, month, day).strftime(_DATES[v]).encode("ascii")


def decode(family: str, version: int, wire: bytes) -> tuple[str, ...]:
    """Apply only the requested decoder. Syntax failures become ValueError."""
    _family(family)
    v = _index(version, 2)
    if not isinstance(wire, bytes) or not wire:
        raise ValueError("Expected a nonempty byte string")
    try:
        if family == "zlib":
            stream = zlib.decompressobj(_WINDOWS[v])
            raw = stream.decompress(wire) + stream.flush()
            if not stream.eof or stream.unused_data:
                raise ValueError("Expected exactly one complete compressed stream")
            fields = json.loads(raw.decode("utf-8"))
            if not isinstance(fields, list):
                raise ValueError("Expected a compressed array")
            return _fields(tuple(fields))
        if family == "csv":
            buf = io.StringIO(wire.decode("utf-8"), newline="")
            rows = csv.reader(buf, delimiter=_DELIMITERS[v], strict=True)
            row = next(rows, None)
            if row is None or next(rows, None) is not None:
                raise ValueError("Expected one CSV row")
            return _fields(tuple(row))
        if family == "struct":
            values = _PACK[v].unpack(wire)
            ordered = values[-1:] + values[:-1] if v else values
            return tuple(map(str, ordered))
        if not re.fullmatch(rb"[0-9]{2}/[0-9]{2}/[0-9]{2}", wire):
            raise ValueError("Expected three two-digit calendar fields")
        # Python 3.13 has no date.strptime. The wire contains only a civil date.
        parsed = datetime.strptime(wire.decode("ascii"), _DATES[v]).date()  # noqa: DTZ007
        return str(parsed.day), str(parsed.month), str(parsed.year)
    except (zlib.error, csv.Error, struct.error) as exc:
        raise ValueError(str(exc)) from exc
