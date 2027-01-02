"""Bitwise FP32 write withdrawal with a packed residual correction."""

import numpy as np


def _bits(x):
    return x.view(np.uint32)


def _apply(withdrawn, bitmap, originals):
    # Decode solely from the withdrawn state and the two stored arrays.
    repaired = withdrawn.copy(order="C")
    mask = np.unpackbits(bitmap, count=repaired.size, bitorder="little").astype(bool)
    _bits(repaired).reshape(-1)[mask] = originals
    return repaired


def _counts(name, mask):
    rows = mask.any(axis=1)
    return {
        name + "Components": int(mask.sum()),
        name + "Rows": int(rows.sum()),
        name + "Pairs": int(rows.reshape(-1, 2).any(axis=1).sum()),
    }


def _lengths(x):
    # The stored states stay FP32. Accumulate lengths in FP64, even for
    # subnormals and near-maximum FP32 inputs.
    return np.linalg.norm(np.asarray(x, dtype=np.float64, order="C"), axis=1)


def _summary(values):
    return {
        "min": float(values.min()),
        "median": float(np.median(values)),
        "max": float(values.max()),
    }


def restore(h, delta):
    """Audit two FP32 write/withdraw cycles on adjacent pairs of state rows.

    Active counts describe nonzero deltas, written counts describe bit changes
    at application, and changed counts describe residual bit errors after
    plain subtraction. The correction stores one bit per component plus the
    original 32 bits at each error. Its payload excludes delta and metadata.
    """
    for a in (h, delta):
        if (
            not isinstance(a, np.ndarray)
            or np.ma.isMaskedArray(a)
            or a.dtype != np.float32
            or a.ndim != 2
            or not a.size
            or len(a) % 2
            or not np.isfinite(a).all()
        ):
            raise ValueError("Expected nonempty paired finite FP32 state matrices")
    if h.shape != delta.shape:
        raise ValueError("Expected matching state and write shapes")
    h, delta = np.asarray(h), np.asarray(delta)
    with np.errstate(over="ignore", invalid="ignore", under="ignore"):
        after = h + delta
        withdrawn = after - delta
    if not np.isfinite(after).all() or not np.isfinite(withdrawn).all():
        raise ValueError("Nonfinite FP32 write or withdrawal")

    changed = _bits(withdrawn) != _bits(h)
    bitmap = np.packbits(changed.ravel(), bitorder="little")
    originals = _bits(h)[changed]
    repaired = _apply(withdrawn, bitmap, originals)
    reapplied = repaired + delta
    reversed_state = _apply(reapplied - delta, bitmap, originals)
    before_norms, after_norms = _lengths(h), _lengths(after)
    checks = {
        "correctedExact": np.array_equal(_bits(h), _bits(repaired)),
        "reappliedExact": np.array_equal(_bits(after), _bits(reapplied)),
        "reversedExact": np.array_equal(_bits(h), _bits(reversed_state)),
        "normsExact": (
            np.array_equal(before_norms, _lengths(repaired))
            and np.array_equal(after_norms, _lengths(reapplied))
            and np.array_equal(before_norms, _lengths(reversed_state))
        ),
    }
    if not all(checks.values()):
        raise ArithmeticError("FP32 correction did not restore the write cycle")

    drift = withdrawn.astype(np.float64) - h
    withdrawn_norms = _lengths(withdrawn)
    return {
        "rows": len(h),
        "pairs": len(h) // 2,
        "width": h.shape[1],
        "components": h.size,
        **_counts("active", delta != 0),
        **_counts("written", _bits(after) != _bits(h)),
        **_counts("changed", changed),
        "signedZeroChanges": int((changed & (h == 0) & (withdrawn == 0)).sum()),
        "beforeL2": _summary(before_norms),
        "afterL2": _summary(after_norms),
        "writeL2": _summary(_lengths(delta)),
        "withdrawL2": _summary(withdrawn_norms),
        "driftL2": _summary(_lengths(drift)),
        "maxAbsDrift": float(np.abs(drift).max()),
        "maxAbsNormDrift": float(np.abs(withdrawn_norms - before_norms).max()),
        "fullBytes": h.nbytes,
        "bitmapBytes": bitmap.nbytes,
        "originalBytes": originals.nbytes,
        "correctionBytes": bitmap.nbytes + originals.nbytes,
        "naiveExact": not changed.any(),
        **checks,
    }
