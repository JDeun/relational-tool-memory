"""R5648. Interpolate from a recent-only forecast toward a memory forecast."""

import numpy as np
import rtm_carry_online_budget_confirmation_source_probe_score as probe_score

GRID = np.arange(17) / 16
GRID.setflags(write=False)
FIELDS = ("A", "B", "optimum", "saving")


def evaluate(law, recent, candidates, fitted, actual, cost):
    """Score fixed mixtures, then derive a population Brier diagnostic per arm.

    The continuous optimum uses the evaluation law. It never selects a mixture
    for the policy or optimizes the downstream loss with verification costs.
    """
    law, recent, candidates = (
        np.asarray(x, dtype=np.float64) for x in (law, recent, candidates)
    )
    if (
        recent.ndim != 1
        or law.shape != (len(recent), 3, 2)
        or candidates.ndim != 2
        or not len(candidates)
        or candidates.shape[1] != len(recent)
        or not ((0 <= candidates) & (candidates <= 1)).all()
    ):
        raise ValueError(
            "Expected aligned three-path law, recent forecast and memory arms"
        )

    def score(p):
        return probe_score.evaluate(law, p, fitted, actual, cost, 1.0)

    panel = np.empty((len(candidates), len(GRID), len(probe_score.FIELDS)))
    panel[:, 0] = score(recent)
    delta = candidates - recent
    for i, candidate in enumerate(candidates):
        for j, strength in enumerate(GRID[1:-1], start=1):
            panel[i, j] = score(recent + strength * delta[i])
        # Preserve the exact endpoint even when adding the difference loses bits.
        panel[i, -1] = score(candidate)

    low, high = law.sum(1).T
    a = (delta**2) @ (low + high)
    b = delta @ (high * (1 - recent) - low * recent)
    optimum = np.divide(b, a, out=np.zeros_like(a), where=a > 0).clip(0, 1)
    saving = 2 * optimum * b - optimum**2 * a
    expected = panel[:, :1, 0] - 2 * GRID * b[:, None] + GRID**2 * a[:, None]
    np.testing.assert_allclose(panel[:, :, 0], expected, rtol=0, atol=1e-12)
    return panel, np.column_stack((a, b, optimum, saving))
