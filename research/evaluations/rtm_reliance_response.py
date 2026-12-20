"""R5955. Separate prior shifts from report-dependent changes, without labels."""

import numpy as np
import rtm_reliance_plan as p

DEST = p.data.file(5955, "response-plan")
REG = "754a1e9353028d651f6804e7e8d5a9ef8316ac5f"


def project(u, first, pair, fallback):
    """Preserve each marginal and the number of message-zero assignments."""
    if (
        u.shape != (*first.shape, 3)
        or pair.shape != (*first.shape, 2, 3)
        or fallback.shape != pair.shape
    ):
        raise ValueError("Need three uninspected probabilities per branch")
    if any(
        not np.isfinite(t).all() or t.min() < -1e-14 or t.max() > 1 + 1e-14
        for t in (u, first, pair, fallback)
    ):
        raise ValueError("Invalid probability")
    prob = first[..., None]
    np.testing.assert_allclose(u.sum(-1), 2 - first, atol=1e-12, rtol=0)
    edge = (prob == 0) | (prob == 1)
    q = np.where(edge, 0.5, prob)
    lower = np.maximum(-u / (1 - q), (u - 1) / q)
    upper = np.minimum((1 - u) / (1 - q), u / q)
    x = pair[..., 0, :] - pair[..., 1, :]
    left, right = np.full_like(q, -4.0), np.full_like(q, 4.0)
    # The fitted sum decreases monotonically in the Lagrange multiplier.
    for _ in range(80):
        mid = (left + right) / 2
        z = np.clip(x - mid, lower, upper)
        increase = z.sum(-1, keepdims=True) > -1
        left = np.where(increase, mid, left)
        right = np.where(increase, right, mid)
    z = np.where(edge, fallback[..., 0, :] - fallback[..., 1, :], z)
    raw = np.stack([u + (1 - prob) * z, u - prob * z], axis=-2)
    if raw.min() < -1e-12 or raw.max() > 1 + 1e-12:
        raise ValueError("Infeasible conditional probabilities")
    result = np.clip(raw, 0, 1)
    np.testing.assert_allclose(
        result.sum(-1), np.broadcast_to([1, 2], result.shape[:-1]), atol=1e-12, rtol=0
    )
    np.testing.assert_allclose(
        prob * result[..., 0, :] + (1 - prob) * result[..., 1, :], u, atol=1e-12, rtol=0
    )
    return result


def compute(v):
    u, first, pair = (v[k] for k in ("prior", "positive", "conditional"))
    fallback = pair[:, [4] * 7 + [7, 8, 9, 10]]
    prob = first[..., None]
    blind = prob * pair[..., 0, :] + (1 - prob) * pair[..., 1, :]
    projected = project(u, first, pair, fallback)
    for j in (4, 7, 8, 9, 10):
        np.testing.assert_allclose(projected[:, j], pair[:, j], atol=1e-12, rtol=0)
    return {"projected": projected, "blind": blind, "offset": blind - u}


def report():
    v = p.io.load(p.DEST, p.PINS[5946])
    return {
        "run": 5955,
        "registration": REG,
        "source": p.PINS[5946],
        "arms": p.policy.ARMS,
        "models": p.prior.source.data.plan.MODELS,
        "axes": "projected=model,arm,tool,inspection,true message,remaining. blind and offset omit the true message. Use original purchases and filter.",
    }, compute(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p.io.save(DEST, *report())
