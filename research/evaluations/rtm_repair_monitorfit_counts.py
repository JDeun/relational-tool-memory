"""R7332. Tally target and trusted observations separately, then score each slot."""

import numpy as np


def _counts(n, rate):
    mass = np.ones(1)
    for _ in range(n):
        mass = np.convolve(mass, [1 - rate, rate])
    return mass


def _weights(p, error):
    # The trusted probe can only be wrong because of the inspection itself.
    # A peer can also disagree because its archived sign is wrong.
    wrong_sign = 2 * (1 - p) / 3
    disagreement = error * (1 - wrong_sign) + (1 - error) * wrong_sign
    other = (1 - p) / 3
    mass = _counts(16, error)
    for vector in (
        _counts(15, disagreement),
        [p, other, other, other],
        [0.5, 0.5],
        [1 - error, error],
    ):
        mass = np.kron(mass, vector)
    return mass


def _transitions(state, env):
    weights = np.stack([_weights(p, e) for p, e in env])
    initial = np.arange(4)[:, None, None, None, None]
    final = np.empty((len(env), 8, 16, 8, 4))
    edits = np.empty((len(env), 8, 8))

    def integrate(event):
        return (weights @ event.reshape(weights.shape[1], -1)).reshape(-1, 16, 8)

    # Each panel uses the same branch weights. Accumulate one code at a time
    # so no temporary combines the entire state table and environment axes.
    for panel, destination in enumerate(state):
        edits[:, panel] = integrate(destination != initial).mean(1)
        for code in range(4):
            final[:, panel, :, :, code] = integrate(destination == code)
    return final, edits


def reduce_votes(index, raw, state, env):
    """Return accuracy by environment, panel, strategy, model and method."""
    index, raw, state, env = map(np.asarray, (index, raw, state, env))
    if (
        env.ndim != 2
        or env.shape[1] != 2
        or len(env) == 0
        or env.dtype.kind != "f"
        or not ((env > 0) & (env < [1, 0.5])).all()
    ):
        raise ValueError("Expected archive probabilities and inspection error rates")
    if (
        index.shape != (8, 128, 3)
        or index.dtype.kind not in "iu"
        or not np.isin(index[..., 0], range(8)).all()
        or not np.isin(index[..., 1:], (0, 1)).all()
        or raw.shape != (8, 2, 4, 128, 85)
        or not np.isin(raw, (-1, 0, 1)).all()
        or state.shape != (8, 17, 16, 4, 2, 2, 16, 8)
        or state.dtype.kind not in "iu"
        or state.min() < 0
        or state.max() > 3
    ):
        raise ValueError("Invalid ticket index, votes, or inspection states")
    slot = 2 * index[..., 0] + index[..., 1]
    if not (np.sort(slot, axis=1) == np.repeat(np.arange(16), 8)).all():
        raise ValueError("Expected eight tickets per slot")

    target = np.where(index[..., 2] == 0, 1, -1)[:, None, None, :, None]
    credit = np.where(raw == 0, 0.5, raw == target)
    order = np.argsort(slot, axis=1)[:, None, None, :, None]
    sorted_credit = np.take_along_axis(credit, order, axis=3)
    scores = sorted_credit.reshape(8, 2, 4, 16, 8, 85).mean(4)
    final, edits = _transitions(state, env.astype(float))
    return {
        "accuracy": np.einsum("epsao,pmosr->epamr", final, scores) / 16,
        "clean": final[..., 0].mean(2),
        "edit": edits,
    }
