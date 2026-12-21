"""R7159. Calibrate inspection persistence on a separate set of historical pairs."""

import math

import numpy as np
import rtm_repair_freshtrust_data as first
from rtm_repair_oneaudit_policy import MIX

io, PINS = first.io, first.PINS
REG = "8463d374042b717e306c54be4908657661111c91"
GRID = np.arange(5) / 4
MONITORS = ("blind", "trusted")
SIGNS = np.array([[1, 1], [-1, -1], [-1, 1], [1, -1]], np.int8)
N = 16


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-causecal-{label}.json"


DEST = file(7159, "policy")


def responses(data, execute):
    """Enumerate diagnostic outcomes, keeping role labels out of inference."""
    rows = data["historyExample"].reshape(N, 4, 2)
    if not np.array_equal(rows[:, :2, 0], rows[:, 2:, 0]):
        raise ValueError("Missing paired history")
    raw = np.array(
        [execute(k // 2, b, rows[k, v, 0]) for k, v, b in np.ndindex(N, 2, 2)]
    ).reshape(N, 2, 2)
    if (
        not np.array_equal(raw, rows[:, :, 1].reshape(N, 2, 2).transpose(0, 2, 1))
        or (raw[:, :, 0] == raw[:, :, 1]).any()
    ):
        raise ValueError("Inspection does not match the stored response pair")
    observed = np.empty((4, 2, 2, N), np.int8)
    for w, v in np.ndindex(4, 2):
        shown = rows[:, v + (2 if SIGNS[w, v] < 0 else 0), 1]
        observed[w, v] = np.where(raw[:, v].T == shown, 1, -1)
    return raw, observed


def event_rates(observed):
    """Mismatch probability of the two observed signs, not of the tools' outputs."""
    if observed.shape != (4, 2, 2, N) or not np.isin(observed, [-1, 1]).all():
        raise ValueError("Invalid observed signs")
    disagree = observed[:, 0, :, None, :] != observed[:, 1, None, :, :]
    if not (disagree == disagree[..., 0, None]).all():
        raise ValueError("Unbalanced calibration slots")
    first = np.array([0.8, 0.2])
    joint = (1 - GRID[:, None, None]) * np.outer(first, first) + GRID[
        :, None, None
    ] * np.diag(first)
    blind = np.einsum("iw,cab,wab->ic", MIX / 100, joint, disagree[..., 0])
    trusted = np.broadcast_to(blind[1], blind.shape)
    return np.stack((blind, trusted))


def binomial(rates):
    if not np.isfinite(rates).all() or ((rates < 0) | (rates > 1)).any():
        raise ValueError("Invalid event probability")
    k = np.arange(N + 1)
    r = rates[..., None]
    return np.array([math.comb(N, int(i)) for i in k]) * r**k * (1 - r) ** (N - k)


def infer(rates):
    if rates.shape != (2, 5):
        raise ValueError("Only the reference mismatch rates are visible")
    likelihood = binomial(rates).swapaxes(1, 2)
    normalizer = likelihood.sum(-1, keepdims=True)
    if (normalizer <= 0).any():
        raise ValueError("Impossible observed count")
    posterior = likelihood / normalizer
    return posterior, posterior @ GRID, posterior.argmax(-1)


def report():
    from rtm_repair_farbank_tools import execute

    old = io.load(first.DEST, PINS[7132])
    raw, observed = responses(old, execute)
    rates = event_rates(observed)[:, 0]
    posterior, estimate, mode = infer(rates)
    return {
        "run": 7159,
        "registration": REG,
        "sources": [PINS[7132]],
        "monitors": MONITORS,
        "grid": GRID.tolist(),
        "layout": "Calibration uses 16 pairs of actual function calls from earlier operations. Only the count of disagreeing match signs is supplied to the estimator. Posterior, conditional mean and modal index by monitor and count.",
    }, {
        "rawReply": raw,
        "matches": observed,
        "rates": rates,
        "posterior": posterior,
        "estimate": estimate,
        "mode": mode,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
