"""R6170–6178 direct counts for full equality signatures of ordered triples."""

from fractions import Fraction
from math import lcm

import numpy as np


def _inputs(keys, bins):
    keys, bins = np.asarray(keys), np.asarray(bins)
    if keys.ndim != 2 or bins.shape != keys.shape or not keys.shape[1]:
        raise ValueError("expected matching case-by-candidate matrices")
    for values, limit in ((keys, 4096), (bins, 16)):
        if (
            values.dtype.kind not in "iu"
            or np.any(values < 0)
            or np.any(values >= limit)
        ):
            raise ValueError(f"expected integer indices in [0, {limit})")
    return keys, bins


def _histogram(keys, bins, key):
    """Count all matching occurrences in each of the 16 sign bins, by case."""
    row, col = np.nonzero(keys == key)
    code = row * 16 + bins[row, col].astype(np.int64)
    return np.bincount(code, minlength=len(keys) * 16).reshape(len(keys), 16)


def _validation(histogram, target, numerator, denominator):
    # Exact comparison keeps permutation-equivalent candidates tied even if
    # their floating point sums would accumulate in a different order.
    unit = lcm(*map(int, denominator))
    scaled = np.array(
        [
            int(a) * (unit // int(b))
            for a, b in zip(numerator, denominator, strict=True)
        ],
        dtype=object,
    )
    total = histogram @ scaled
    sizes = histogram.sum(axis=1)
    loss = Fraction(int(np.count_nonzero(sizes == 0)), 4)
    for size in np.unique(sizes[sizes > 0]):
        mask = sizes == size
        divisor = unit * int(size)
        residual = total[mask] - target[mask].astype(object) * divisor
        loss += Fraction(int(residual @ residual), divisor**2)
    return loss / len(target)


def fit(keys, bins, y, split=6144):
    """Estimate per-occurrence probabilities and select by per-case held-out Brier."""
    keys, bins = _inputs(keys, bins)
    y = np.asarray(y)
    if y.shape != (len(keys),) or not np.isin(y, (-1, 1)).all():
        raise ValueError("expected one signed target per case")
    if not isinstance(split, (int, np.integer)) or not 0 < split < len(keys):
        raise ValueError("training and validation must both contain cases")
    positive = y == 1
    code = keys[:split].astype(np.int64) * 16 + bins[:split].astype(np.int64)
    count = np.bincount(code.ravel(), minlength=4096 * 16).reshape(4096, 16)
    yes = np.bincount(code[positive[:split]].ravel(), minlength=4096 * 16).reshape(
        4096, 16
    )
    signatures = np.flatnonzero(count.any(axis=1))
    numerator = yes[signatures] + 1
    denominator = count[signatures] + 2
    scores = []
    for i, key in enumerate(signatures):
        hits = _histogram(keys[split:], bins[split:], key)
        scores.append(_validation(hits, positive[split:], numerator[i], denominator[i]))
    # Signatures are sorted, so the first exact minimum is the smallest key.
    winner = signatures[scores.index(min(scores))]
    return {
        "keys": signatures,
        "tables": numerator / denominator,
        "validation": np.asarray(scores, dtype=np.float64),
        "selected": np.asarray(winner),
    }


def predict(keys, bins, fitted):
    """Average the selected signature's predictions. No matching triple gives 0.5."""
    keys, bins = _inputs(keys, bins)
    index = np.flatnonzero(fitted["keys"] == fitted["selected"])
    if index.size != 1:
        raise ValueError("selected signature must identify one trained table")
    hits = _histogram(keys, bins, fitted["selected"])
    count = hits.sum(axis=1)
    mass = hits @ fitted["tables"][index[0]]
    return np.divide(mass, count, out=np.full(len(keys), 0.5), where=count > 0)
