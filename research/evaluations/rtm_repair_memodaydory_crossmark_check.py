"""Independent scalar audit of crossed prefix and edit markers."""

from collections import Counter

import numpy as np

_REFERENCE = (0, 1, 2, 0, 0, 2, 1, 0)
# The two bits describe the prefix and edit reversals, respectively.
_VARIANTS = {
    "original": (0,),
    "prefix": (0, 2),
    "edit": (0, 1),
    "both": (0, 3),
    "factorial": (0, 1, 2, 3),
}


def _decode(index, row):
    block, variant = divmod(index, 4)
    field, template = divmod(block, 4)
    code, question = divmod(field, 2)
    reference = _REFERENCE[code]
    if reference:
        p, j = divmod(variant, 2)
        p += 1
        j += 1
    else:
        p = j = 0
    changed = code >> 2
    common = (code >> 1) & 1
    side = code & 1
    labels = (1 - side, side) if question == changed else (common, common)
    expected = (
        code,
        question,
        template,
        p,
        j,
        int(changed == 0 or j != 0),
        int(changed == 1 or p != 0),
        *labels,
    )
    if tuple(row) != expected:
        raise ValueError(f"Wrong synthetic record at position {index}")
    # Keep the nominal variant index on unmarked rows so duplicate rows
    # contribute exactly once per requested intervention.
    return variant ^ (3 if reference == 2 else 0)


def _majority(n, balance):
    # Each tally is positives minus negatives. Its magnitude is the gain
    # above an even split, in units of half an example.
    return (n + sum(map(abs, balance.values()))) // 2


def _summarize(group):
    prefix, edit, both, conflict = (Counter() for _ in range(4))
    for _, q, _, p, j, d0, d1, a, b in group:
        conflict[q, p, j, d0, d1] += 1 if a != b else -1
        for source, label in enumerate((a, b)):
            sign = 1 if label else -1
            prefix[q, source, p, d0, d1] += sign
            edit[q, source, j, d0, d1] += sign
            both[q, source, p, j, d0, d1] += sign
    n = len(group)
    return [
        2 * n,
        n,
        _majority(2 * n, prefix),
        _majority(2 * n, edit),
        _majority(2 * n, both),
        _majority(n, conflict),
    ]


def verify(rows):
    """Validate canonical rows and count hits from visible features only."""
    if (
        not isinstance(rows, np.ndarray)
        or rows.dtype != np.int64
        or rows.shape != (256, 9)
    ):
        raise ValueError("Expected a 256 by 9 int64 array")
    records = rows.tolist()
    variants = [_decode(i, row) for i, row in enumerate(records)]
    return {
        name: _summarize(
            [row for row, v in zip(records, variants, strict=True) if v in allowed]
        )
        for name, allowed in _VARIANTS.items()
    }
