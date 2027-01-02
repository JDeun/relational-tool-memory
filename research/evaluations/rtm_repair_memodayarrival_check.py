"""Independent finite-queue replay and analytic latency break-even points."""

import numpy as np

_LAGS = np.arange(4)


def _cut(blocks, simultaneous):
    """Intersect the active serial response lines with the batch mean."""
    # Each order's response is the upper envelope of lines with slopes
    # -lag. The batch mean grows by 1.5 ms per ms of arrival spacing.
    # Each intersection is a lower bound on the true crossing. Continuing
    # beyond it requires at least one active lag to decrease. Ties choose
    # the smallest lag, so there are at most 64 * (0+1+2+3) changes.
    gap = 0.0
    for _ in range(64 * 6 + 2):
        lag = (blocks - gap * _LAGS).argmax(axis=-1)
        intercept = np.take_along_axis(blocks, lag[..., None], axis=-1).mean()
        crossing = (intercept - simultaneous) / (1.5 + lag.mean())
        if crossing <= gap:
            return gap
        gap = crossing
    raise ArithmeticError("Serial latency envelope exceeded its finite piece count")


def check(steps, batch, gaps, latencies, cuts):
    """Verify response times for four equally spaced arrivals and return cutoffs."""
    if np.ndim(gaps) != 1 or not len(gaps):
        raise ValueError("Expected a vector of arrival gaps")
    for values, shape in (
        (steps, (2, 6, 64, 4)),
        (batch, (2, 6, 64)),
        (gaps, (len(gaps),)),
        (latencies, (len(gaps), 2, 2, 6, 64, 4)),
        (cuts, (2, 6)),
    ):
        if (
            values.shape != shape
            or values.dtype != np.float64
            or not np.isfinite(values).all()
            or np.any(values < 0)
        ):
            raise ValueError(
                f"Expected finite nonnegative float64 times of shape {shape}"
            )

    # Finish_j = max_k(arrival_k + work from k through j). Subtract
    # arrival_j before maximizing to avoid subtracting large timestamps.
    blocks = np.full((*steps.shape, 4), -np.inf)
    for j in range(4):
        blocks[..., j, : j + 1] = steps[..., j::-1].cumsum(axis=-1)
    for i, gap in enumerate(gaps):
        serial = (blocks - gap * _LAGS).max(axis=-1)
        together = batch[..., None] + gap * _LAGS[::-1]
        np.testing.assert_allclose(
            latencies[i],
            np.stack((serial, together), axis=1),
            atol=1e-8,
            rtol=1e-10,
            err_msg=f"Response latency at gap index {i}",
        )

    analytic = np.empty((2, 6))
    for index in np.ndindex(analytic.shape):
        analytic[index] = _cut(blocks[index], batch[index].mean())
    np.testing.assert_allclose(cuts, analytic, atol=1e-8, rtol=1e-10)
    return analytic
