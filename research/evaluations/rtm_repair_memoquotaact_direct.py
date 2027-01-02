"""Weighted exact-action lookup with a separate held-out information bound."""

from collections import defaultdict
from math import fsum, isclose

import numpy as np

KEYS = (
    ("past", "current", "probe", "reliability"),
    ("past", "current", "reliability"),
    ("current", "probe"),
    ("past", "current", "probe"),
    ("current",),
)


def _public(d, site):
    rows = d["site"] == site
    if rows.shape != (128,) or rows.sum() != 64:
        raise ValueError(f"Expected 64 rows for {site}")
    preferred = d["preferred"][rows]
    if preferred.shape != (64,) or not np.isin(preferred, ("amber", "slate")).all():
        raise ValueError("Expected a preferred lane")
    fields = {}
    for name in KEYS[0]:
        column = d[name][rows]
        if (
            column.shape != (64,)
            or column.dtype.kind not in "biu"
            or not np.isin(column, [0, 1]).all()
        ):
            raise ValueError(f"Expected binary {name}")
        fields[name] = column
    keys = [list(zip(*(fields[k] for k in key), strict=True)) for key in KEYS]
    return rows, (preferred == "slate").astype(np.int64), keys


def _fit(d, site):
    rows, preferred, keys = _public(d, site)
    # Slice before validating so the prediction path never inspects test labels
    # or test mass, even to check their ranges or normalization.
    weight = d["weight"][rows]
    target = d["target"][rows]
    if (
        weight.shape != (64,)
        or weight.dtype.kind not in "fiu"
        or not np.isfinite(weight).all()
        or (weight < 0).any()
        or not isclose(fsum(weight), 1, rel_tol=0, abs_tol=1e-12)
    ):
        raise ValueError("Expected unit probability mass on this site")
    if (
        target.shape != (64, 2)
        or target.dtype.kind not in "iu"
        or not np.isin(target[:, 0], [0, 1]).all()
        or not np.isin(target[:, 1], np.arange(1, 9)).all()
    ):
        raise ValueError("Expected lane index and amount from 1 through 8")
    # Ordered codes 0..7 choose the preferred lane, 8..15 the other.
    action = 8 * (target[:, 0] != preferred) + target[:, 1].astype(np.int64) - 1
    tables = []
    for panel in keys:
        bins = defaultdict(lambda: [[] for _ in range(16)])
        for key, code, mass in zip(panel, action, weight, strict=True):
            if mass > 0:
                bins[key][code].append(mass)
        tables.append({key: [fsum(v) for v in cells] for key, cells in bins.items()})
    return tables


def predict(d):
    """Fit on north, return south predictions in their original order."""
    tables = _fit(d, "north")
    _, preferred, keys = _public(d, "south")
    result = np.empty((64, len(KEYS), 2), dtype=np.int64)
    for j, (panel, table) in enumerate(zip(keys, tables, strict=True)):
        for i, key in enumerate(panel):
            if key not in table:
                raise ValueError(f"No north support for {KEYS[j]} category {key}")
            other, index = divmod(int(np.argmax(table[key])), 8)
            result[i, j] = preferred[i] ^ other, index + 1
    return result


def ceiling(d):
    """Diagnostic only. Sum optimal south action masses over observed keys."""
    return np.array(
        [fsum(max(cell) for cell in table.values()) for table in _fit(d, "south")]
    )
