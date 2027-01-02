"""Direct rule and row decisions from damaged eight-state records and one reply."""

import numpy as np

NAMES = (
    "peak",
    "plain",
    "drop",
    "sum4",
    "sum16",
    "sum64",
    "row4",
    "row16",
    "row64",
    "iid16",
    "iidRow16",
)


def _rules():
    states = np.arange(8)
    q, main, partner = ((states & bit) != 0 for bit in (4, 2, 1))
    axes = np.stack((q, main, partner, main == partner))
    return np.stack((~axes, axes), axis=1).reshape(8, 8)


_RULES = _rules()


def _read(sim, cost, top, allowed, kernels):
    # Each record splits its vote equally across its closest compatible rules.
    tied = cost == cost.min(axis=2, keepdims=True)
    count = tied.sum(axis=2, keepdims=True)
    adjusted = sim[..., None] - np.log(count) / 16
    support = np.where(tied, adjusted, -2.0)
    peak = support.max(axis=1)
    plain = np.where(tied, sim[..., None], -2.0).max(axis=1)
    support[np.arange(len(sim)), top] = -2.0
    drop = support.max(axis=1)

    votes = kernels @ (tied / count)
    # Independent bit errors at probability 1/4 give odds 1:3 per mismatch.
    likelihood = np.power(3.0, -cost)
    likelihood /= likelihood.sum(axis=2, keepdims=True)
    posterior = kernels[:, 1:2] @ likelihood

    def best(values):
        eligible = np.where(allowed[:, None], values, -np.inf)
        return _RULES[eligible.argmax(axis=-1)]

    def rows(values):
        mass = np.where(allowed[:, None], values, 0.0)
        return mass @ _RULES > mass @ ~_RULES

    return np.concatenate(
        (
            best(np.stack((peak, plain, drop), axis=1)),
            best(votes),
            rows(votes),
            best(posterior),
            rows(posterior),
        ),
        axis=1,
    )


def direct(sim, observed, choice, past_choice, states):
    """Return decisions in display order for checking the request or its nearest record."""
    sim, observed, choice, past_choice, states = map(
        np.asarray, (sim, observed, choice, past_choice, states)
    )
    if (
        sim.ndim != 2
        or sim.shape[1] != 80
        or sim.dtype != np.float64
        or not np.isfinite(sim).all()
        or (np.abs(sim) > 1 + 1e-12).any()
    ):
        raise ValueError("Expected finite float64 cosine similarities to 80 records")
    n = len(sim)
    if (
        observed.shape != (n, 80, 8)
        or observed.dtype.kind not in "iu"
        or not np.isin(observed, (0, 1)).all()
    ):
        raise ValueError("Expected binary observations in canonical state order")
    for probe in (choice, past_choice):
        if (
            probe.shape != (n,)
            or probe.dtype.kind not in "iu"
            or not ((probe >= 0) & (probe < 8)).all()
        ):
            raise ValueError("Expected one state index per query")
    if (
        states.shape != (n, 8)
        or states.dtype.kind not in "iu"
        or not (np.sort(states, axis=1) == np.arange(8)).all()
    ):
        raise ValueError("Expected a permutation of the eight states per query")

    distance = (observed[:, :, None, :] != _RULES).sum(axis=-1, dtype=np.float64)
    top = sim.argmax(axis=1)
    rows = np.arange(n)
    beta = np.array([4.0, 16.0, 64.0])[None, :, None]
    kernels = np.exp(beta * (sim - sim[rows, top, None])[:, None])
    result = np.empty((n, 2, 8, 2, len(NAMES)), bool)
    for reply in (0, 1):
        for past in (0, 1):
            cost = distance.copy()
            if past:
                # Condition only the nearest record before recomputing minima.
                match = _RULES[:, past_choice].T == reply
                cost[rows, top] = np.where(match, cost[rows, top], np.inf)
                allowed = np.ones((n, 8), bool)
            else:
                allowed = _RULES[:, choice].T == reply
            decisions = _read(sim, cost, top, allowed, kernels)
            result[:, reply, :, past] = np.take_along_axis(
                decisions.transpose(0, 2, 1), states[:, :, None], axis=1
            )
    return result
