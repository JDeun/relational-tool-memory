"""Scalar replay of the post-seal source-switch ranking diagnostic."""

from math import isclose

import numpy as np


def _rows(scores, contrasts, yes, conflict, english, layout):
    for a, shape, dtype in (
        (scores, (14, 8, 4, 2), np.float32),
        (contrasts, (11, 8, 4), np.float64),
        (yes, (8, 4, 2), np.bool_),
        (conflict, (8, 4), np.bool_),
        (english, (8, 4), np.bool_),
    ):
        if a.shape != shape or a.dtype != dtype or not np.isfinite(a).all():
            raise ValueError("Invalid route factor input")
    if (
        layout.shape != (8, 4)
        or layout.dtype.kind not in "iu"
        or sorted(layout.flat) != list(range(32))
    ):
        raise ValueError("Expected a permutation of the 32 question pairs")
    rows = {}
    for b, k in np.ndindex(8, 4):
        index = int(layout[b, k])
        first, second = yes[b, k].tolist()
        if (first != second) != conflict[b, k] or (index % 2 == 0) != english[b, k]:
            raise ValueError("Question type or language disagrees with the panel")
        # Read each cell as a Python float before any subtraction. Contrast
        # routing policies at fixed instructions, then average each effect.
        a, b1 = scores[8, b, k].tolist()
        c, d = scores[11, b, k].tolist()
        values = [((a - c) + (d - b1)) / 2, ((a + c) - (b1 + d)) / 2]
        for path in (0, 1, 2, 3, 5, 8, 10, 11, 12):
            left, right = scores[path, b, k].tolist()
            values.append(left - right)
        for i, v in enumerate(values):
            if not isclose(v, contrasts[i, b, k], rel_tol=1e-12, abs_tol=1e-12):
                raise ValueError("Signed contrast disagrees with the sealed margins")
        rows[index] = (first, second, values)
    for j in range(0, 32, 2):
        if rows[j][:2] != rows[j + 1][:2]:
            raise ValueError("Translated questions must agree on both answers")
    return rows


def _win(left, right):
    return 0.5 if abs(left) == abs(right) else float(abs(left) > abs(right))


def check(scores, contrasts, yes, conflict, english, layout):
    """Match by situation and language, then count every win and half-tie."""
    rows = _rows(scores, contrasts, yes, conflict, english, layout)
    pairs = []
    for start in range(0, 32, 4):
        for language in (0, 1):
            first, second = rows[start + language], rows[start + language + 2]
            if first[0] == first[1]:
                first, second = second, first
            if first[0] == first[1] or second[0] != second[1]:
                raise ValueError("Expected one conflict per situation and language")
            pairs.append((first[2], second[2], 1 if first[0] else -1))

    result = {
        name: []
        for name in ("auc", "english", "korean", "paired", "orientation", "zeros")
    }
    for i in range(11):
        for name, group in (
            ("auc", pairs),
            ("english", pairs[::2]),
            ("korean", pairs[1::2]),
        ):
            total = sum(_win(x[i], y[i]) for x, _, _ in group for _, y, _ in group)
            result[name].append(total / len(group) ** 2)
        result["paired"].append(sum(_win(x[i], y[i]) for x, y, _ in pairs) / 16)
        result["orientation"].append(sum(sign * x[i] > 0 for x, _, sign in pairs))
        result["zeros"].append(sum(x[i] == 0 for x, _, _ in pairs))

    # Overall requires a strict win against d0, d8 and all five direct paths.
    # Within each language only d0 and d8 matter, and equality is sufficient.
    auc = result["auc"]
    result["promising"] = all(auc[0] > auc[i] for i in (2, 3, 4, 5, 6, 7, 10)) and all(
        result[key][0] >= result[key][i]
        for key in ("english", "korean")
        for i in (2, 7)
    )
    return result
