"""R7335. Independent tally of inspections on both inputs of every slot."""

import numpy as np


def _peers(p, error):
    # The archived error indicators are in orientation order. Each new probe
    # disagrees exactly when its error bit differs from the archived one.
    q = (1 - p) / 3
    prior = np.array([p, q, q, q])
    probe = np.array([1 - error, error])
    branch = np.kron(prior, np.kron(probe, probe)).reshape(4, 2, 2)
    rates = np.zeros(3)
    for w, (first, second) in enumerate(((0, 0), (1, 1), (1, 0), (0, 1))):
        for b0, b1 in np.ndindex(2, 2):
            rates[(b0 ^ first) + (b1 ^ second)] += branch[w, b0, b1]

    # Build up the histogram one peer at a time. Two disagreements increment
    # neither of the explicitly tracked counts.
    table = np.ones((1, 1))
    for n in range(1, 16):
        new = np.zeros((n + 1, n + 1))
        new[1:, :-1] += rates[0] * table
        new[:-1, 1:] += rates[1] * table
        new[:-1, :-1] += rates[2] * table
        table = new
    law = np.concatenate([row[: 16 - a] for a, row in enumerate(table)])
    return rates, law, np.kron(law, branch.ravel())


def _transitions(state, weights):
    initial = np.arange(4)[:, None, None, None, None]
    final = np.empty((len(weights), 8, 16, 5, 4))
    edits = np.empty((len(weights), 8, 5))

    def integrate(event):
        return (weights @ event.reshape(weights.shape[1], -1)).reshape(-1, 16, 5)

    for panel, destination in enumerate(state):
        edits[:, panel] = integrate(destination != initial).mean(1)
        for code in range(4):
            final[:, panel, :, :, code] = integrate(destination == code)
    return final, edits


def reduce_votes(index, raw, state, env):
    """Return per-environment marginals and ticket credit for five strategies."""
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
        or state.shape != (8, 136, 4, 2, 2, 16, 5)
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
    distributions = [_peers(p, e) for p, e in env.astype(float)]
    rates, law, weights = map(np.stack, zip(*distributions, strict=True))
    final, edits = _transitions(state, weights)
    return {
        "accuracy": np.einsum("epsao,pmosr->epamr", final, scores) / 16,
        "clean": final[..., 0].mean(2),
        "edit": edits,
        "law": law,
        "rates": rates,
    }
