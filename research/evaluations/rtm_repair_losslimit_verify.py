"""R6893. Reconstruct all decisions and a dual ceiling without the allocation code."""

from itertools import product

import numpy as np
import rtm_repair_losslimit_policy as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6893, "verify")


def changes(q, n):
    """Joint weighted reward deltas by relation, count, replies, action."""
    signs = np.array(list(product((-1, 1), repeat=2)))
    masks = np.array([[1, 1], [1, -1], [-1, 1], [-1, -1]])
    reward = (
        signs[:, None, None, :] == signs[None, :, None, :] * masks[None, None]
    ).mean(-1)
    difference = reward - reward[:, :, :1]
    rows = []
    for c in (1, 0, -1):
        targets = (1 + c * signs.prod(-1)) / 4
        noise = np.where(signs[:, None] == signs[None, :], q, 1 - q).prod(-1)
        weight = targets[:, None] * noise
        same = weight[:, [0, 3]].sum()
        pmf = np.array([1.0])
        for _ in range(n):
            pmf = np.convolve(pmf, [1 - same, same])
        expected = (difference * weight[..., None]).sum(0)
        rows.append(pmf[:, None, None] * expected)
    return np.stack(rows)


def replay(delta, flip, price, budgets):
    h = delta.shape[1]
    if (
        not np.isfinite(price).all()
        or not (price >= 0).all()
        or not ((flip >= 0) & (flip <= 1)).all()
        or flip[:, :, h:].any()
        or not np.isin(flip[:, 1], [0, 1]).all()
    ):
        raise ValueError("Bad certificate or policy")
    # Enumerate all four actions, including changes to the strong response.
    coupled = (delta[0] + delta[2]) / 2
    lagrangian = coupled[None] + price[:, None, None, None] * delta[1]
    ceiling = price * budgets + lagrangian.max(-1).sum((1, 2))
    values = np.einsum("bvko,rko->bvr", flip[:, :, :h], delta[..., 1])
    return ceiling, values


def audit(data):
    limits = np.array([0.0, 0.005, 0.01, 0.02])
    values = []
    bounds = []
    for j, q in enumerate(([0.9, 0.75], [0.8, 0.625])):
        for n in range(21):
            cap, v = replay(
                changes(np.asarray(q), n),
                data["flip"][j, n],
                data["dual"][j, n],
                limits,
            )
            values.append(v)
            bounds.append(cap)
    cap = np.asarray(bounds).reshape(2, 21, 4)
    x = np.asarray(values).reshape(2, 21, 4, 2, 3)
    err = np.array(
        [
            abs(x[..., 0] - data["gain"]).max(),
            abs(x[..., 2] - data["gain"]).max(),
            abs(x[..., 1] + data["loss"]).max(),
            np.maximum(0, -x[..., 1] - limits[None, None, :, None]).max(),
            abs(cap - x[..., 0, 0]).max(),
            abs(x[:, :, 0]).max(),
        ]
    )
    if not np.isfinite(err).all() or err.max() > 1e-12:
        raise ValueError("Independent enumeration or dual bound failed")
    return {"improvement": x, "ceiling": cap, "errors": err, "passed": np.asarray(True)}


def report():
    data = io.load(src.DEST, PINS[6892])
    return {
        "run": 6893,
        "registration": REG,
        "sources": [PINS[6892]],
        "layout": "Relative to own only, last axis positive coupling, independence, negative coupling. The dual covers all four joint decisions. Errors for positive gain, negative gain, independent loss, budget, tightness and zero-budget result.",
    }, audit(data)


if __name__ == "__main__":
    io.save(DEST, *report())
