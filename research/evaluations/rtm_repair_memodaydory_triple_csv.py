"""A full-featured CSV reader with configurable pairwise incompatibilities."""

from itertools import combinations
from numbers import Integral

import rtm_repair_memodaydory_probe_csv as probe_csv

PAIRS = tuple(combinations(range(5), 2))


def accepts(faults: int, record: str) -> int:
    """Validate the record, then reject conflicting syntax in the literal CSV."""
    if (
        not isinstance(faults, Integral)
        or isinstance(faults, bool)
        or not 0 <= faults < 1 << len(PAIRS)
    ):
        raise ValueError("Expected a ten-bit integer mask")
    faults = int(faults)
    if not probe_csv.accepts(31, record):
        return 0

    # The validated fields cannot contain a separator or a line break. Inspect
    # the raw quantity because csv.reader has already stripped its quotes.
    header, row = record.splitlines()
    sep = ";" if ";" in header else ","
    qty = row.rsplit(sep, 1)[-1]
    inside = qty.removeprefix('"')
    used = (
        sep == ";",
        header.isupper(),
        inside.startswith(" "),
        inside.removeprefix(" ").startswith("+"),
        qty.startswith('"'),
    )
    for bit, (i, j) in enumerate(PAIRS):
        if faults & (1 << bit) and used[i] and used[j]:
            return 0
    return 1


def trial(faults: int, required: int) -> int:
    """Construct a CSV independently of the reader's incompatibilities."""
    return accepts(faults, probe_csv.make_record(required))
