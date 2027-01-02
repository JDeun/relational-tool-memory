"""Three in-memory repair tasks with indistinguishable failure diagnostics."""

import itertools
import operator

NAMES = (
    "itertools.combinations_with_replacement / itertools.permutations",
    "operator.itemgetter / str.format_map",
    "builtins.hex / builtins.range",
)

# Each field has its own operation, valid value and malformed replacement.
_PAIRS = (
    (
        (lambda r: tuple(itertools.combinations_with_replacement("abc", r)), 2, -1),
        (lambda r: tuple(itertools.permutations("xyz", r)), 3, -2),
    ),
    (
        (operator.itemgetter("shade"), {"shade": "blue"}, {"size": 3}),
        ("color {shade}".format_map, {"shade": "green"}, {"pattern": "plain"}),
    ),
    (
        (hex, 255, "255"),
        (range, 12, "12"),
    ),
)


def run(pair: int, bad_first: bool, fix_first: bool | None) -> tuple[bool, str]:
    """Apply at most one field replacement and return only the actual receipt."""
    if pair not in range(len(_PAIRS)):
        raise ValueError("unknown repair pair")
    fields = _PAIRS[pair]
    values = [good for _, good, _ in fields]
    bad = 0 if bad_first else 1
    values[bad] = fields[bad][2]
    if fix_first is not None:
        fix = 0 if fix_first else 1
        values[fix] = fields[fix][1]
    try:
        for (operation, _, _), value in zip(fields, values, strict=True):
            operation(value)
    except (ValueError, KeyError, TypeError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return True, ""
