"""A small CSV reading task with five independently enabled conventions."""

import csv
from io import StringIO
from numbers import Integral


def _mask(value):
    if (
        not isinstance(value, Integral)
        or isinstance(value, bool)
        or not 0 <= value <= 31
    ):
        raise ValueError("Expected a five-bit integer mask")
    return int(value)


def make_record(required: int) -> str:
    """Construct a literal record without consulting reader capabilities."""
    required = _mask(required)
    sep = ";" if required & 1 else ","
    header = sep.join(("ID", "QTY") if required & 2 else ("id", "qty"))
    qty = (" " if required & 4 else "") + ("+" if required & 8 else "") + "17"
    if required & 16:
        qty = f'"{qty}"'
    return f"{header}\na{sep}{qty}\n"


def accepts(enabled: int, record: str) -> int:
    """Parse a header and one data row, validating the decoded fields."""
    enabled = _mask(enabled)
    if not isinstance(record, str):
        return 0
    delimiters = (",", ";") if enabled & 1 else (",",)
    quoting = csv.QUOTE_MINIMAL if enabled & 16 else csv.QUOTE_NONE
    for delimiter in delimiters:
        reader = csv.reader(
            StringIO(record, newline=""),
            delimiter=delimiter,
            quoting=quoting,
            strict=True,
        )
        try:
            header, row = reader
        except (ValueError, csv.Error):
            continue
        if header != ["id", "qty"] and not (enabled & 2 and header == ["ID", "QTY"]):
            continue
        if len(row) != 2 or row[0] != "a":
            continue
        qty = row[1]
        if enabled & 4:
            qty = qty.removeprefix(" ")
        if enabled & 8:
            qty = qty.removeprefix("+")
        if qty == "17":
            return 1
    return 0


def trial(enabled: int, required: int) -> int:
    """Run the reader on the independently constructed record."""
    return accepts(enabled, make_record(required))
