"""R5909. Freeze selection and both possible replies with fallible mapping checks."""

from math import comb

import numpy as np
import rtm_identifier_policy as policy
import rtm_retrieval_plan as base

io = base.io
DEST = base.data.prior.file(5909, "noisy-plan")
REG = "c74ae3f1698d46b7a63c9feb3c9eeb4983e5cb56"
GRID = np.array([0.0, 0.1, 0.2, 0.25, 0.4, 0.5])
POLICIES = ("skip", "trust", "prior", "softOnly", "adaptive", "given")
Q = 0.25
PRICE = 0.04
THRESHOLD = (1 - 8 / np.sqrt(241)) / 2


def settings():
    n = np.arange(9)[:, None]
    dist = (
        np.array([comb(8, k) for k in range(9)])[:, None]
        * GRID**n
        * (1 - GRID) ** (8 - n)
    )
    np.testing.assert_allclose(dist.sum(0), 1.0, atol=1e-14, rtol=0)
    r = (dist @ GRID) / dist.sum(1)
    zero = np.zeros_like(dist)
    estimated = zero + r[:, None]
    rate = np.stack(
        [zero + 0.5, zero, zero + GRID.mean(), estimated, estimated, zero + GRID]
    )
    weights = np.stack([dist, dist.mean(axis=1, keepdims=True) + zero]) / len(GRID)
    np.testing.assert_allclose(weights.sum((1, 2)), 1.0, atol=1e-14, rtol=0)
    return rate, weights


def posterior(r):
    if not np.isfinite(r).all() or (r < 0).any() or (r > 0.5).any():
        raise ValueError("Expected symmetric reporting noise up to chance")
    w = Q + (1.0 - 2.0 * Q) * r
    pos = Q * (1 - r) / w
    neg = Q * r / (1 - w)
    gain = (Q * (1 - Q) * (1 - 2 * r)) ** 2 / (w * (1 - w))
    np.testing.assert_allclose(w * pos + (1 - w) * neg, Q, atol=2e-15, rtol=0)
    np.testing.assert_allclose(
        w * (pos - Q) ** 2 + (1 - w) * (neg - Q) ** 2, gain, atol=2e-15, rtol=0
    )
    return np.stack([neg, pos], axis=-1), gain


def freeze(prob, original):
    if (
        prob.shape != (3, 2, 2, 2, 48)
        or original.dtype != bool
        or not np.array_equal(original, policy.plan(prob)["mask"])
    ):
        raise ValueError("Changed source policy")
    rate, weight = settings()
    post, gain = posterior(rate)
    # An accepted report changes the probability of a flip. It never labels the item.
    decision = gain.copy()
    decision[3] = decision[1]
    strength = 2 * np.maximum(prob, 1 - prob) - 1
    worth = decision[..., None, None, None, None, None] * strength**2
    # All nonzero coefficients preserve the original gross-benefit ordering.
    mask = original & (np.round(worth, 14) > PRICE)
    if mask[0].any() or (mask.sum(-1) > 12).any() or (mask & ~original).any():
        raise ValueError("Unfunded report")
    for i in (1, 3):
        np.testing.assert_array_equal(mask[i], np.broadcast_to(original, mask[i].shape))
    if mask[5, :, 3:].any():
        raise AssertionError("Buying above the price boundary")
    pre = Q + (1 - 2 * Q) * prob
    pred = []
    for j in range(2):
        f = post[..., j, None, None, None, None, None]
        pred.append(np.where(mask, f + (1 - 2 * f) * prob, pre))
    return {
        "grid": GRID,
        "weights": weight,
        "rate": rate,
        "posterior": post,
        "gain": gain,
        "prob": prob,
        "original": original,
        "mask": mask,
        "prediction": np.stack(pred),
    }


def report():
    import rtm_noisy_archive as archive

    x = archive.predictions()
    return {
        "registration": REG,
        "run": 5909,
        "sources": [5856, 5873, 5890],
        "policies": POLICIES,
        "models": base.primary.MODELS,
        "arms": ["direct", "initialInternal"],
        "q": Q,
        "price": PRICE,
        "threshold": float(THRESHOLD),
        "axes": "prob=suite,model,arm,orientation,item. mask prepends policy,history error count,current error index. prediction additionally prepends reported flip. weights=stable or independent,history error count,current error index.",
    }, freeze(x["prob"], x["mask"])


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
