"""R5639 segment moments and R5672 archive posterior diagnostics."""

import numpy as np

FIELDS = ("pairMoment", "raw", "lambda")
N = 16


def estimate(counts, t, fitted):
    """Return the centered pair moment, raw estimate and clipped strength.

    The final axis of counts indexes histories. The mismatch total t is the
    only observation used from each history. All leading axes are retained.
    """
    counts, t, fitted = (np.asarray(x, dtype=float) for x in (counts, t, fitted))
    if (
        counts.ndim < 1
        or t.shape != (counts.shape[-1],)
        or not (np.isfinite(counts) & (counts >= 0)).all()
        or not ((0 <= t) & (t <= N) & (t == np.floor(t))).all()
        or fitted.shape != (2,)
        or not ((0 <= fitted) & (fitted <= 1)).all()
    ):
        raise ValueError("Invalid history weights, mismatch totals or fitted rates")
    total = counts.sum(-1)
    if not ((total > 0) & np.isfinite(total)).all():
        raise ValueError("Each draw must have positive finite mass")

    mu = fitted.mean()
    gap = fitted[1] - fitted[0]
    # Sum (X_i - mu)(X_j - mu) over ordered pairs i != j. Given segment
    # classes, independence gives gap²/4 times ((2h-N)² - N) in expectation.
    pairs = t * (t - 1) - 2 * (N - 1) * mu * t + N * (N - 1) * mu**2
    moment = (counts @ pairs) / total
    raw = np.zeros_like(moment)
    if gap > 0:
        with np.errstate(over="raise", divide="raise", invalid="raise"):
            raw = (N + 4 * moment / gap**2) / N**2
    if not np.isfinite(moment).all() or not np.isfinite(raw).all():
        raise ArithmeticError("Nonfinite coherence estimate")
    return np.stack((moment, raw, np.clip(raw, 0, 1)), axis=-1)


def diagnostic(states, child, p, reference, mass):
    """Check the fixed-K mismatch rate and one-inspection posterior averages.

    Branch order is mismatch, match. The reference changes only the weights
    assigned to the two outcomes, never the parent or child predictions.
    """
    from rtm_carry_online_budget_confirmation_source_archive_policy import graph

    states, child = map(np.asarray, (states, child))
    if child.dtype.kind != "i" or not np.array_equal(child, graph(states)):
        raise ValueError("Expected the complete archive inspection graph")
    p, reference, mass = (np.asarray(x, dtype=np.float64) for x in (p, reference, mass))
    if (
        any(
            x.shape != (len(states), 4)
            or not (x > 0).all()
            or not (abs(x.sum(1) - 1) <= 1e-12).all()
            for x in (p, reference)
        )
        or mass.shape != (len(states),)
        or not (mass >= 0).all()
        or not abs(mass.sum() - 1) <= 1e-12
    ):
        raise ValueError(
            "Expected positive four-cell posteriors and normalized state mass"
        )

    k = states[:, 0]
    mismatch = p[:, 1] + p[:, 2]
    span = max(float(np.ptp(mismatch[k == value])) for value in np.unique(k))
    result = {
        "mRange": span,
        "residualMax": [],
        "residualRMS": [],
        "referenceMax": [],
        "referenceRMS": [],
    }
    for branch, (no, yes) in enumerate(((1, 2), (0, 3))):
        rows = child[:, branch, 0] >= 0
        weights = mass[rows]
        if weights.sum() <= 0:
            raise ValueError("Each inspection requires positive available state mass")
        zero, one = child[rows, branch].T
        base = p[zero]
        step = p[one] - base
        for label, q in (("residual", p), ("reference", reference)):
            rate = q[rows, yes] / (q[rows, no] + q[rows, yes])
            error = p[rows] - (base + rate[:, None] * step)
            rms = np.sqrt(np.average((error**2).mean(1), weights=weights))
            result[label + "Max"].append(float(np.max(abs(error))))
            result[label + "RMS"].append(float(rms))
    return result
