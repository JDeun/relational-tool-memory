"""Recompute purchases and posterior weights independently of the acquisition loop."""

import numpy as np


def reconstruct(selected, reply):
    """Update only the inspected source, predicting both priors before reading its bit."""
    grid = np.arange(0.025, 1.0, 0.05)
    prior = (1 - grid) ** 2
    prior /= prior.sum()
    belief = np.broadcast_to(prior, (*selected.shape[:-1], 2, len(grid))).copy()
    weights = np.empty((*selected.shape, 2))
    for t in range(selected.shape[-1]):
        belief = (95 * belief + prior) / 96
        checked = selected[..., t, None] == np.arange(2)
        bit = reply[..., t, None]
        weights[..., t, :] = np.where(checked, 1 - 2 * bit, belief @ (1 - 2 * grid))
        like = np.where(bit[..., None] == 1, grid, 1 - grid)
        updated = belief * like
        updated /= updated.sum(-1, keepdims=True)
        belief = np.where(checked[..., None], updated, belief)
    return weights


def verify(w, data, parts):
    selected, reply = data["selected"], data["reply"]
    equal = np.testing.assert_array_equal
    f = data["focus"][:, w["ticket"]]
    q = ((1 + np.tanh(f * 0.5)) * 0.5)[:, None]
    raw = parts[w["observed"]]
    signals = raw.sum(-1)
    support = np.stack((q * signals[..., 0], (q - 1) * signals[..., 1]), axis=-1)
    if selected.shape != support.shape[:-1] or reply.shape != selected.shape:
        raise ValueError("Unexpected selection shape")
    past = np.zeros((*support.shape[:-2], 2, 16), dtype=np.int8)
    count = np.zeros(past.shape[:-1], int)
    for t in range(selected.shape[-1]):
        prob = (1 + past.sum(-1)) / (4 + np.minimum(count, 16))
        scores = support[..., t, :]
        other = (scores * (1 - 2 * prob))[..., ::-1]
        # The value before probing is identical for either purchase.
        expectation = (1 - prob) * abs(scores + other) + prob * abs(-scores + other)
        diff = expectation[..., 1] - expectation[..., 0]
        random = w["explore"][..., t] | (abs(diff) <= 1e-12)
        source = np.where(random, w["coin"][..., t], diff > 0)
        observed = np.where(w["offered"][..., t], source, -1)
        equal(observed, selected[..., t])
        for j in (0, 1):
            pick = observed == j
            bit = w["damage"][..., t, j]
            equal(reply[..., t][pick], np.broadcast_to(bit, pick.shape)[pick])
            # Keep newest first, unlike the acquisition ring.
            row = past[..., j, :]
            row[pick] = np.concatenate(
                (reply[..., t][pick, None], row[pick, :-1]), axis=-1
            )
            count[..., j] += pick
    equal(reply == -1, selected == -1)
    weight = reconstruct(selected, reply)
    error = np.abs(weight - data["weight"])
    np.testing.assert_allclose(weight, data["weight"], atol=1e-12, rtol=0)
    i, j, k = np.ogrid[:2, :2, :16]
    idx = (i[..., None], j[..., None], k[..., None], w["time"])
    features = np.stack([raw[idx] * x[idx][..., None] for x in weight]).transpose(
        0, 4, 1, 2, 3, 5, 6
    )
    np.testing.assert_allclose(features, data["history"], atol=1e-12, rtol=0)
    return error.max(axis=(1, 2, 3, 4, 5))
