"""Independent in-memory operations for a second cohort of two-field repairs."""

import math
from collections import deque

NAMES = (
    "str.partition / bytes.rpartition",
    "collections.deque.pop / collections.deque.popleft",
    "math.gcd / math.isqrt",
)

# Local queues are rebuilt on every call so a successful pop cannot affect
# another observation. All stored inputs are immutable.
_FIELDS = (
    (
        ("volume:page".partition, ":", ""),
        (b"row,cell".rpartition, b",", b""),
    ),
    (
        (lambda items: deque(items).pop(), ("paper", "ink"), ()),
        (lambda items: deque(items).popleft(), ("tile", "glaze"), ()),
    ),
    (
        (lambda n: math.gcd(n, 18), 24, 24.5),
        (math.isqrt, 81, 81.25),
    ),
)


def run(pair: int, bad_first: bool, fix_first: bool | None) -> tuple[bool, str]:
    """Replace one input if requested, then return the native execution receipt."""
    if pair not in range(len(_FIELDS)):
        raise ValueError("unknown repair pair")
    left, right = _FIELDS[pair]
    a, b = (left[2], right[1]) if bad_first else (left[1], right[2])
    if fix_first is not None:
        if fix_first:
            a = left[1]
        else:
            b = right[1]
    try:
        left[0](a)
        right[0](b)
    except (ValueError, IndexError, TypeError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""
