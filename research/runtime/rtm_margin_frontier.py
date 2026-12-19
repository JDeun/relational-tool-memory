"""Archive-only margin thresholds for delayed corruption estimates."""

import numpy as np


def mass_above(cuts, gaps, weights):
    """Exact strict thresholding, including tied scores."""
    order = np.argsort(gaps, kind="stable")
    cumulative = np.r_[np.cumsum(weights[order][::-1])[::-1], 0.0]
    return cumulative[np.searchsorted(gaps[order], cuts, side="right")]


def frontier(samples):
    """Each archive holds per-path weights, margins and choices for three rotations."""
    values = [np.zeros(1)]
    for w, g, c in samples:
        if (
            g.shape != c.shape
            or g.shape != (*w.shape, 3)
            or not np.isin(c, [1, 2]).all()
        ):
            raise ValueError("Expected both competing rotations")
        if (
            not (np.isfinite(w).all() and np.isfinite(g).all())
            or w.min() < 0
            or w.sum() <= 0
        ):
            raise ValueError("Invalid archive")
        values.append(g[g > 0])
    cuts = np.r_[np.unique(np.concatenate(values)), np.inf]
    stats = []
    for w, g, c in samples:
        mass = w.ravel() / w.sum()
        false = mass_above(cuts, g[..., 0].ravel(), mass)
        correct = (
            sum(
                mass_above(cuts, g[..., j].ravel(), mass * (c[..., j].ravel() == 3 - j))
                for j in [1, 2]
            )
            / 2
        )
        stats.append(np.stack([false, correct], axis=-1))
    return cuts, np.stack(stats)


def select(cuts, stats, constrained=True):
    safe = np.all(0.01 * stats[..., 1] - 0.99 * stats[..., 0] >= -1e-12, axis=0)
    indices = np.flatnonzero(safe if constrained else np.ones_like(safe))[::-1]
    false, correct = stats.mean(0)[indices].T
    # The prior mixture never puts weight on a rate above 16%.
    ids = [
        indices[(p * correct - (1 - p) * false).argmax()] for p in np.arange(161) / 1000
    ]
    if constrained:
        assert safe[ids].all()
    return cuts[ids]


def apply(table, rate, gap, candidate):
    if table.shape != (161,) or not ((0 <= rate) & (rate <= 0.160000000001)).all():
        raise ValueError("Outside the support of the delayed estimate")
    if (
        gap.shape != candidate.shape
        or not np.isfinite(gap).all()
        or gap.shape[:-1] != rate.shape
    ):
        raise ValueError("One past-only estimate per group")
    threshold = table[np.rint(rate * 1000).astype(int)]
    return np.where(gap > threshold[..., None], candidate, 0)
