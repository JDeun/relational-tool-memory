"""Two-world maximin randomization over 28 diagnostic rule pairs."""

import numpy as np

_LEFT, _RIGHT = np.triu_indices(28, 1)


def mix(reward):
    """Maximize the worse expected reward, preferring pure choices on ties.

    Attainable rewards form a planar convex hull. Away from the diagonal
    the lower reward is linear, so an optimum is attained at a vertex or
    where an edge crosses the diagonal. Enumerating all chords covers both.
    """
    reward = np.asarray(reward)
    if (
        reward.ndim != 3
        or reward.shape[1:] != (2, 28)
        or reward.dtype != np.float64
        or not np.isfinite(reward).all()
        or (reward < 0).any()
        or (reward > 1 + 1e-12).any()
    ):
        raise ValueError(
            "Expected finite float64 probabilities for two worlds and 28 pairs"
        )

    a, b = reward[:, 0], reward[:, 1]
    gap = a - b
    left, right = gap[:, _LEFT], gap[:, _RIGHT]
    crossing = ((left > 0) & (right < 0)) | ((left < 0) & (right > 0))
    # Solve w * left + (1 - w) * right = 0 only for strict crossings.
    w = np.divide(right, right - left, out=np.zeros_like(right), where=crossing)
    x = w * a[:, _LEFT] + (1 - w) * a[:, _RIGHT]
    y = w * b[:, _LEFT] + (1 - w) * b[:, _RIGHT]
    mixed = np.where(crossing, np.minimum(x, y), -np.inf)
    pure = np.minimum(a, b)
    candidates = np.concatenate((pure, mixed), axis=1)
    best = candidates.max(axis=1, keepdims=True)
    chosen = (candidates >= best - 1e-12).argmax(axis=1)

    arms = np.repeat(chosen[:, None], 2, axis=1)
    weight = np.ones(len(reward), dtype=np.float64)
    use_mix = chosen >= 28
    j = chosen[use_mix] - 28
    arms[use_mix, 0] = _LEFT[j]
    arms[use_mix, 1] = _RIGHT[j]
    weight[use_mix] = w[use_mix, j]
    value = candidates[np.arange(len(reward)), chosen]
    return {"arms": arms, "weight": weight, "value": value}
