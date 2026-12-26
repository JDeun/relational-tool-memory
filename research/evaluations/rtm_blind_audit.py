"""Independent scalar audit of signed posteriors for paired binary observations."""

import numpy as np


def verify(past, signal, truth, estimated):
    """Check all four posterior rules on the four possible sign pairs per history."""
    histories = tuple(np.asarray(a) for a in (past, signal, truth))
    for a in histories:
        if (
            a.shape != (48, 16)
            or a.dtype.kind not in "iu"
            or not ((a == 1) | (a == -1)).all()
        ):
            raise ValueError("Expected integer histories of 48 by 16 signs")
    estimates = np.asarray(estimated)
    if (
        estimates.shape != (48, 2, 2, 4)
        or estimates.dtype.kind != "f"
        or not np.isfinite(estimates).all()
    ):
        raise ValueError("Expected finite signed estimates of shape (48, 2, 2, 4)")

    worst = 0.0
    for row in range(48):
        observations = list(zip(*(a[row].tolist() for a in histories), strict=True))
        m_hits = sum(m == y for m, b, y in observations)
        b_hits = sum(b == y for m, b, y in observations)
        n = len(observations)
        for i, m0 in enumerate((-1, 1)):
            for j, b0 in enumerate((-1, 1)):
                group = [b == y for m, b, y in observations if (m == b) == (m0 == b0)]
                conditional = b0 * (2 * sum(group) - len(group)) / (len(group) + 2)

                # Multiplying the smoothed counts directly cancels both
                # marginal denominators and the common uniform prior.
                masses = []
                for y0 in (-1, 1):
                    m_count = m_hits if m0 == y0 else n - m_hits
                    b_count = b_hits if b0 == y0 else n - b_hits
                    masses.append((m_count + 1) * (b_count + 1))
                odds = (masses[1] - masses[0]) / sum(masses)
                reference = b0 * (2 * b_hits - n) / (n + 2)
                memory = m0 * (2 * m_hits - n) / (n + 2)
                for k, value in enumerate((conditional, odds, reference, memory)):
                    gap = abs(float(estimates[row, i, j, k]) - value)
                    if gap > 1e-12:
                        raise ValueError(
                            f"Posterior mismatch at {(row, i, j, k)} with error {gap}"
                        )
                    worst = max(worst, gap)
    return worst
