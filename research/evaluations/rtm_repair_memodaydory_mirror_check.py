"""Independent thin-SVD check of a shared reflection for each endpoint pair."""

import numpy as np


def _pair(states, steps, probe, reflected, rank):
    # Use each input's own scale on *both* sides of its Gram comparison.
    # The separate max and Euclidean scalings avoid overflow and underflow
    # while normalizing finite vectors near the limits of the input dtype.
    rows = np.vstack((states, probe, steps)).astype(np.float64)
    scale = abs(rows).max(axis=1, keepdims=True)
    nonzero = scale[:, 0] != 0
    scale[~nonzero] = 1
    rows /= scale
    lengths = np.linalg.norm(rows, axis=1, keepdims=True)
    lengths[~nonzero] = 1
    rows /= lengths
    if reflected[~nonzero[3:]].any():
        raise ValueError("A zero step must stay zero")
    if np.array_equal(steps[0], -steps[1]) and not np.array_equal(
        reflected[0], -reflected[1]
    ):
        raise ValueError("Opposite steps must stay opposite")
    with np.errstate(over="ignore", under="ignore"):
        observed = reflected.astype(np.float64) / scale[3:] / lengths[3:]
    if not np.isfinite(observed).all() or abs(observed).max() > 2:
        raise ValueError("Invalid reflected scale")

    constraints = rows[:3][nonzero[:3]]
    try:
        _, singular, right = np.linalg.svd(constraints, full_matrices=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("Cannot resolve constraint span") from exc
    # An SVD singular value need not equal a sequential orthogonalization
    # residual. Refuse a decade on either side of the normalized 1e-12 cut.
    if ((singular >= 1e-13) & (singular <= 1e-11)).any():
        raise ValueError("Ambiguous constraint rank")
    kept = singular > 1e-12
    if rank != kept.sum():
        raise ValueError("Incorrect constraint rank")
    basis = right[kept]
    unit_steps = rows[3:]
    expected = 2 * ((unit_steps @ basis.T) @ basis) - unit_steps
    # Roundoff of the exported dtype plus an FP64 reduction allowance.
    # Only the inferred direction is sensitive to the basis condition.
    reduction = 64 * np.finfo(np.float64).eps * np.sqrt(rows.shape[1])
    rounding = 16 * np.finfo(steps.dtype).eps
    condition = singular[0] / singular[kept][-1]
    tolerance = min(1e-4, rounding + reduction * condition)
    if (np.linalg.norm(observed - expected, axis=1) > tolerance).any():
        raise ValueError("Incorrect shared reflection")

    # Compare all 25 entries, including step-to-step inner products and
    # both writes' projections onto each original endpoint and the probe.
    after = np.vstack((rows[:3], observed))
    discarded = singular[~kept].max(initial=0.0)
    gram_error = abs(after @ after.T - rows @ rows.T)
    if gram_error.max() > 2 * (rounding + reduction + discarded):
        raise ValueError("Changed pair Gram matrix")


def verify(state, step, probe, reflected, rank):
    """Audit consecutive pairs for R = 2P - I without forming a d-by-d matrix."""
    if (
        type(state) is not np.ndarray
        or state.ndim != 2
        or not state.shape[0]
        or state.shape[0] % 2
        or state.shape[1] < 4
        or state.dtype not in (np.float32, np.float64)
    ):
        raise ValueError("Expected nonempty paired FP32 or FP64 state rows")
    n, d = state.shape
    for array, shape, dtype, name in (
        (state, (n, d), state.dtype, "state"),
        (step, (n, d), state.dtype, "step"),
        (probe, (d,), state.dtype, "probe"),
        (reflected, (n, d), state.dtype, "reflected"),
        (rank, (n // 2,), np.int64, "rank"),
    ):
        if (
            type(array) is not np.ndarray
            or array.dtype != dtype
            or array.shape != shape
            or not np.isfinite(array).all()
        ):
            raise ValueError(f"Invalid {name}")
    if not probe.any():
        raise ValueError("Zero probe")
    for i, value in enumerate(rank):
        pair = slice(2 * i, 2 * i + 2)
        _pair(state[pair], step[pair], probe, reflected[pair], value)
    return True
