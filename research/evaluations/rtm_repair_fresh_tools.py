"""Two-field calls with native diagnostics shared by the two possible faults."""

import heapq
import statistics
from decimal import Context, Decimal, InvalidOperation

NAMES = (
    "str.ljust / str.center",
    "heapq.nsmallest / statistics.median_low",
    "decimal.Decimal.sqrt / decimal.Decimal.quantize",
)


def _root(value):
    return value.sqrt(context=Context(prec=3, traps=[InvalidOperation]))


def _round(value):
    return value.quantize(
        Decimal("0.1"), context=Context(prec=3, traps=[InvalidOperation])
    )


# Each operation takes a separate good or malformed input. The decimal calls
# use private contexts so that a failure cannot leave flags on another call.
_PAIRS = (
    (
        (lambda fill: "book".ljust(8, fill), "_", "=="),
        (lambda fill: "shelf".center(9, fill), "-", ".."),
    ),
    (
        (lambda seq: heapq.nsmallest(1, seq), (1, 3), (1, "3")),
        (statistics.median_low, (8, 4), (8, "4")),
    ),
    (
        (_root, Decimal(9), Decimal(-9)),
        (_round, Decimal("10.42"), Decimal(1042)),
    ),
)


def run(pair: int, bad_first: bool, fix_first: bool | None) -> tuple[bool, str]:
    """Replace at most one input, then return success or the first exception."""
    if pair not in range(len(_PAIRS)):
        raise ValueError("unknown repair pair")
    left, right = _PAIRS[pair]
    a, b = (left[2], right[1]) if bad_first else (left[1], right[2])
    if fix_first is not None:
        if fix_first:
            a = left[1]
        else:
            b = right[1]
    try:
        left[0](a)
        right[0](b)
    except (TypeError, InvalidOperation) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""
