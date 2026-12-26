"""Training-only linearized write directions and threshold diagnostics."""

import math

import numpy as np
from rtm_repair_memodaydory_cut_rule import unit


def _array(x, shape):
    if (
        not isinstance(x, np.ndarray)
        or x.dtype != np.float64
        or x.shape != shape
        or not np.isfinite(x).all()
    ):
        raise ValueError(f"Expected finite FP64 array {shape}")


def _active(a, J, vector):
    if not isinstance(J, np.ndarray) or J.ndim != 3 or min(J.shape) < 1:
        raise ValueError("Expected one or more scenarios of nonempty Jacobians")
    n, _, d = J.shape
    _array(J, (n, 8, d))
    _array(a, (n, 8))
    _array(vector, (d,))
    mask = a != 0
    x = a[mask]
    with np.errstate(over="ignore", under="ignore"):
        mass = x * x
        total = float(mass.sum())
    if not math.isfinite(total) or np.any(mass == 0):
        raise ValueError("Squared amplitudes outside FP64 range")
    return x, J[mask], mass, total


def _principal(rows, reference):
    """Top eigenvector of rows.T @ rows without constructing a d by d matrix."""
    if not rows.any():
        return np.zeros_like(reference)
    # The top right-singular subspace is the leading Gram eigenspace.
    _, s, right = np.linalg.svd(rows / np.max(np.abs(rows)), full_matrices=False)
    tol = 64 * np.finfo(float).eps * max(rows.shape)
    top = right[s[0] - s <= tol * s[0]]
    # P[:,k] = top.T @ top[:,k]. Its norm equals ||top[:,k]||.
    k = int(np.flatnonzero(np.linalg.norm(top, axis=0) > tol)[0])
    v = unit(top.T @ top[:, k])
    # P[k,k] is positive, so the canonical sign is already selected at ties.
    return -v if v @ reference < -tol else v


def directions(a, J, w):
    """Return the answer, maximal signed slope and maximal energy directions."""
    active, rows, mass, _ = _active(a, J, w)
    with np.errstate(over="ignore", invalid="ignore"):
        weighted = rows * mass[:, None]
        steps = rows * active[:, None]
    if not np.isfinite(weighted).all() or not np.isfinite(steps).all():
        raise ValueError("Weighted Jacobian outside FP64 range")
    try:
        # Use accurate sums so exact cancellation yields a zero direction.
        summed = np.array([math.fsum(col) for col in weighted.T])
    except OverflowError as exc:
        raise ValueError("Signed slope outside FP64 range") from exc
    slope = unit(summed)
    return unit(w), slope, _principal(steps, slope)


def diagnostics(a, J, v, s, threshold=0.25):
    """Count possible and predicted changes from local derivatives only."""
    active, rows, mass, total = _active(a, J, v)
    _array(s, a.shape)
    if (
        isinstance(threshold, bool)
        or not isinstance(threshold, (float, int, np.floating))
        or not math.isfinite(threshold)
        or threshold < 0
    ):
        raise ValueError("Expected a finite nonnegative threshold")
    if v.any() and not math.isclose(float(np.linalg.norm(v)), 1.0, rel_tol=1e-12):
        raise ValueError("Direction must be unit length or zero")
    base = s[a != 0]
    with np.errstate(over="ignore", invalid="ignore"):
        derivative = rows @ v
        step = active * derivative
        slope = float((mass * derivative).sum() / total) if total else 0.0
        energy = float((step * step).sum())
        bound = np.abs(active) * np.linalg.norm(rows, axis=1)
        prediction = base + step
    if (
        not math.isfinite(slope)
        or not math.isfinite(energy)
        or not np.isfinite(bound).all()
        or not np.isfinite(prediction).all()
    ):
        raise ValueError("Linearized diagnostics outside FP64 range")
    distance = np.abs(np.abs(base) - threshold)
    before = np.abs(base) >= threshold
    after = np.abs(prediction) >= threshold
    return {
        "slope": slope,
        "energy": energy,
        "active": len(active),
        "withinBound": int((bound >= distance).sum()),
        "withinStep": int((np.abs(step) >= distance).sum()),
        "add": int((~before & after).sum()),
        "lose": int((before & ~after).sum()),
    }
