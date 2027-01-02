"""Exact sentinel allocation and post-seal audit of crossed source decisions."""

from fractions import Fraction
from itertools import product

import numpy as np


def _gain(k, link):
    low, high = Fraction(1, 32), Fraction(12, 32)
    total = Fraction(0)
    # Enumerate ordered transcripts. The decision always assumes linkage,
    # including when the simulated control is independent or misleading.
    for tape in product((False, True), repeat=k):
        failures = sum(tape)
        mass = {e: e**failures * (1 - e) ** (k - failures) for e in (low, high)}
        if mass[low] <= mass[high]:
            continue
        for change, error in ((low, high), (high, low)):
            control = {
                "linked": mass[error],
                "unlinked": (mass[low] + mass[high]) / 2,
                "reversed": mass[change],
            }[link]
            # A single new site suffices by linearity. Agreement contributes
            # nothing, a true change rescues one hit, an error costs one.
            for moved, wrong in product((False, True), repeat=2):
                p = (change if moved else 1 - change) * (error if wrong else 1 - error)
                if moved != wrong:
                    total += control * p * (1 if moved else -1) / 2
    return total * (8 - k)


def certificate():
    """Expected net source hits per 32 sites relative to keeping all old sources."""
    gains = [_gain(k, "linked") for k in range(9)]
    best = gains.index(max(gains))
    controls = [_gain(3, key) for key in ("linked", "unlinked", "reversed")]
    if best != 3 or controls != [gains[3], 0, -gains[3]]:
        raise ArithmeticError("Unexpected allocation or control symmetry")
    return {
        "gains": list(map(float, gains)),
        "bestK": best,
        **dict(
            zip(("linked", "unlinked", "reversed"), map(float, controls), strict=True)
        ),
    }


def verify(bank, endpoint_hits, summary):
    """Check routing and the exact linear response under full endpoint crossing."""
    pred, old, truth = (bank[key] for key in ("pred", "old", "truth"))
    endpoints = np.asarray(endpoint_hits)
    n = len(old)
    if (
        not n
        or pred.shape != (n, 3, 2, 4, 5, 32)
        or pred.dtype != np.int8
        or old.shape != (n, 32)
        or truth.shape != (n, 2, 32)
        or any(not ((x == 1) | (x == -1)).all() for x in (old, truth, pred))
        or endpoints.ndim != 2
        or endpoints.shape[1] != 2
        or not len(endpoints)
        or endpoints.dtype.kind not in "iu"
        or endpoints.min() < 0
        or endpoints.max() > 32
    ):
        raise ValueError("Invalid signed worlds or endpoint counts")
    np.testing.assert_array_equal(pred[:, :, :, :2], pred[:, :, :, 2:])
    sources = np.empty((6, 3, 4), dtype=np.float64)
    sources[0] = (truth == old[:, None, :]).sum(-1).mean()
    for method in range(5):
        correct = pred[..., method, :] == truth[:, None, :, None, :]
        sources[method + 1] = correct.sum(-1).mean(axis=(0, 2))

    # Both orientations expose all 64 endpoints. On reversal, the invariant
    # answers are unchanged and each conflict answer changes its truth value.
    conflict, invariant = endpoints.astype(np.float64).T
    reversed_hits = 32 - conflict + invariant
    slope = (conflict - 16) / 32
    answers = reversed_hits[:, None, None, None] / 2 + np.multiply.outer(slope, sources)
    for key, expected in (
        ("sourceHits", sources),
        ("answers", answers),
        ("slope", slope),
    ):
        actual = np.asarray(summary[key])
        if actual.shape != expected.shape:
            raise ValueError(f"Unexpected layout for {key}")
        np.testing.assert_allclose(
            actual, expected, rtol=0, atol=1e-12, equal_nan=False
        )
    return {
        "reproduced": True,
        "restored": True,
        "arms": len(endpoints),
        "reversedHits": reversed_hits.astype(int).tolist(),
        "slope": slope.tolist(),
    }
