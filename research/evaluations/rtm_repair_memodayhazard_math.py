"""R8666. Independent intervention rankings and paired group resampling."""

from itertools import pairwise

import numpy as np


def verify_masks(public):
    """Rank by observed switches with exact posterior comparisons at the cutoff."""
    history, changes = (np.asarray(public[k]) for k in ("history", "changes"))
    shape = (2, 512, 8)
    for x, width in ((history, 17), (changes, 2)):
        if (
            x.shape != (*shape, width)
            or x.dtype != np.int64
            or not np.isin(x, (0, 1)).all()
        ):
            raise ValueError("Expected complete binary int64 histories and SKU changes")
    random = np.random.default_rng(866402).random(shape)
    out = np.zeros((6, *shape), dtype=bool)
    for env in range(2):
        for group in range(512):
            scores = [
                sum(a != b for a, b in pairwise(row))
                for row in history[env, group].tolist()
            ]
            useful = [i for i, (a, b) in enumerate(changes[env, group]) if a != b]
            order = sorted(range(8), key=random[env, group].__getitem__)
            rank = sorted(useful, key=scores.__getitem__, reverse=True)
            # With equal priors the posterior exceeds 4/20 iff 5H > 3L.
            # H and L are the high and low likelihoods scaled by 20**16.
            bayes = []
            for i in rank:
                k = scores[i]
                high = 9**k * 11 ** (16 - k)
                low = 19 ** (16 - k)
                if 5 * high > 3 * low:
                    bayes.append(i)
            selections = (
                [i for i in rank if 5 * (scores[i] + 1) > 18],
                [],
                order,
                [i for i in order if i in useful],
                rank,
                bayes,
            )
            for arm, choices in enumerate(selections):
                out[arm, env, group, choices[:2]] = True
    return out


def verify_intervals(hits):
    """Draw the same 512 groups across both environments and all nine arms."""
    x = np.asarray(hits)
    if x.shape != (2, 3, 9, 2, 512, 8) or x.dtype != bool:
        raise ValueError(
            "Expected binary hits for each model, seed, arm, environment, group and order"
        )
    # Each cell contains at most 24 hits. Sum selected cells in int64.
    counts = x.sum(axis=(1, 5), dtype=np.int8)
    delta = (counts[:, :1] - counts[:, 1:]).transpose(0, 2, 1, 3)
    draws = np.random.default_rng(866403).integers(512, size=(4096, 512))
    totals = np.empty((2, 2, 8, 4096), dtype=np.int64)
    for start in range(0, len(draws), 64):
        batch = draws[start : start + 64]
        totals[..., start : start + 64] = delta[..., batch].sum(axis=-1, dtype=np.int64)
    # The linear percentile ranks in 4096 sorted draws are 102+3/8 and 3992+5/8.
    totals.sort(axis=-1)
    lower = 5 * totals[..., 102] + 3 * totals[..., 103]
    upper = 3 * totals[..., 3992] + 5 * totals[..., 3993]
    return np.stack((lower, upper), axis=-1) / (8 * 512 * 3 * 8)
