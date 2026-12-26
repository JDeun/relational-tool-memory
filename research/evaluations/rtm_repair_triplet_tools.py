"""Independent two-field repair tasks for the learned-triplet study."""

import calendar
import itertools

NAMES = (
    "int.to_bytes / int.from_bytes",
    "calendar.monthrange / calendar.monthcalendar",
    "itertools.groupby / builtins.enumerate",
)

# Each entry holds an operation, its working input and one invalid input.
_PAIRS = (
    (
        (lambda order: (51).to_bytes(2, order), "little", "middle"),
        (lambda order: int.from_bytes(b"AB", order), "big", "native"),
    ),
    (
        (lambda month: calendar.monthrange(2024, month), 2, 13),
        (lambda month: calendar.monthcalendar(2025, month), 9, 13),
    ),
    (
        (lambda items: tuple(itertools.groupby(items)), "aaabb", None),
        (lambda items: tuple(enumerate(items)), ("red", "blue"), None),
    ),
)


def run(pair: int, bad_first: bool, fix_first: bool | None) -> tuple[bool, str]:
    """Return success or the first native exception after a local replacement."""
    if pair not in range(len(_PAIRS)):
        raise ValueError("unknown repair pair")
    left, right = _PAIRS[pair]
    values = [left[1], right[1]]
    bad = 0 if bad_first else 1
    values[bad] = _PAIRS[pair][bad][2]
    if fix_first is not None:
        fix = 0 if fix_first else 1
        values[fix] = _PAIRS[pair][fix][1]
    try:
        left[0](values[0])
        right[0](values[1])
    except (ValueError, TypeError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""
