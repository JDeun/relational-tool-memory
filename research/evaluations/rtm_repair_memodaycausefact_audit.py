"""Independent two-factor replay of source revision and cause-conditioned writing."""

import numpy as np


def contexts(scores, ticks, cause, prior, truth, labels):
    """Aggregate stale hits separately at each site before averaging twin worlds."""
    n = len(truth)
    if (
        not n
        or scores.shape != (2, 2, 24, 3, 3, 16, 16)
        or not np.isfinite(scores).all()
        or truth.shape != (n, 2, 32)
        or not np.isin(truth, (-1, 1)).all()
        or labels.shape != (16, 16, 2)
        or not np.isin(labels, (0, 1)).all()
    ):
        raise ValueError(
            "Expected finite reader grids, paired histories and endpoint labels"
        )
    for value in (ticks, cause, prior):
        if (
            value.shape != (n, 2, 2, 4, 32)
            or value.dtype.kind not in "iu"
            or not np.isin(value, (0, 1, 2)).all()
        ):
            raise ValueError("Invalid bank or direction")
        np.testing.assert_array_equal(value[..., :2, :], value[..., 2:, :])
    out = np.zeros((2, 2, 2, 3, 4, n, 16))
    for site in range(32):
        ctx = site % 16
        side = (truth[:, None, :, site] < 0).astype(np.intp)
        live, bank, old = (v[..., 1, site] for v in (ticks, cause, prior))
        # One index addresses the nine (bank, source) combinations.
        routes = np.stack((bank * 3 + live, bank * 3 + old, 6 + live, 6 + old))
        for j, arm in enumerate((0, 3, 4)):
            answers = scores[:, :, arm, :, :, ctx, :].reshape(2, 2, 9, 16) > 0
            hits = (answers[..., None] == labels[ctx]).sum(-2)
            # family, model, intervention, history, regime, twin
            selected = hits[:, :, routes, side]
            out[:, :, :, j, :, :, ctx] += selected.mean(-1).transpose(0, 1, 4, 2, 3)
    return out


def intervals(context):
    """Resample paired histories and contexts once for the four intervention means."""
    if (
        context.ndim != 7
        or context.shape[:5] != (2, 2, 2, 3, 4)
        or context.shape[-1] != 16
        or not context.shape[-2]
        or not np.isfinite(context).all()
    ):
        raise ValueError("Expected paired context counts for the four interventions")
    rng = np.random.default_rng(946101)
    n = context.shape[-2]

    def counts(size):
        return np.stack(
            [
                np.bincount(rng.integers(size, size=size), minlength=size)
                for _ in range(4096)
            ]
        ).astype(float)

    histories = counts(n)
    scenarios = counts(16)
    result = np.empty((2, 2, 2, 3, 6, 2))
    for idx in np.ndindex(2, 2, 2, 3):
        # Differentiate the four paired totals within each draw, including
        # the interaction, before dividing by the number of histories.
        a, b, c, d = [((histories @ row) * scenarios).sum(-1) for row in context[idx]]
        differences = np.stack((a - d, a - b, a - c, c - d, b - d, (a - b) - (c - d)))
        result[idx] = np.percentile(differences / n, [2.5, 97.5], axis=1).T
    return result
