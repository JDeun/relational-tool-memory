"""R5912. Minimize model-implied worst endpoint regret without access to targets."""

import numpy as np
import rtm_noisy_plan as prior
from rtm_prefix_locks import PINS

REG = "7aa09fe043f246d2be69833de8427104e71bffab"
io = prior.io
DEST = prior.base.data.prior.file(5912, "discount-plan")
GRID = np.arange(101) / 100.0
POLICY = ("prior", "half", "full", "minimax")


def benefits(prob, original):
    if (
        prob.shape != (3, 2, 2, 2, 48)
        or original.dtype != bool
        or not np.array_equal(prior.policy.plan(prob)["mask"], original)
    ):
        raise ValueError("Missing historical forecasts or purchase budget")
    rates, weights = prior.settings()
    r0, r1 = rates[[2, 4], :, 0]
    r = (1 - GRID[:, None]) * r0 + GRID[:, None] * r1
    post, gain = prior.posterior(r)
    q = prior.Q
    expected = q + (1 - 2 * q) * r
    slope = post[:, :, 1] - post[:, :, 0]
    actual = q + (1 - 2 * q) * prior.GRID
    second = actual * (1 - actual) + (actual - expected[..., None]) ** 2
    cov = q * (1 - q) * (1 - 2 * prior.GRID)
    saving = 2 * slope[..., None] * cov - (slope[..., None] ** 2) * second
    reduction = np.einsum("shj,lhj->slh", weights, saving)
    support = weights.sum(-1)
    strength = (2 * np.maximum(prob, 1 - prob) - 1) ** 2
    result = []
    for i in range(len(GRID)):
        take = original & (
            np.round(gain[i, :, None, None, None, None, None] * strength, 14)
            > prior.PRICE
        )
        usage = take.mean((-1, -2))
        exposure = (take * strength).mean((-1, -2))
        result.append(
            np.einsum("sh,h...->s...", reduction[:, i], exposure)
            - prior.PRICE * np.einsum("sh,h...->s...", support, usage)
        )
    return r, np.stack(result, axis=1)


def freeze(v):
    prob = v["prob"]
    original = v["original"]
    r, b = benefits(prob, original)
    optimal = b.max(1)
    np.testing.assert_allclose(b[[0, 1], [100, 0]], optimal, atol=1e-12, rtol=0)
    regret = optimal[:, None] - b
    worst = regret.max(0)
    selected = worst.argmin(0)
    chosen = np.stack([np.full_like(selected, i) for i in (0, 50, 100)] + [selected])
    # Policy, history count, suite, model, arm
    rate = np.moveaxis(r[chosen], -1, 1)
    post, gain = prior.posterior(rate)
    strength = (2 * np.maximum(prob, 1 - prob) - 1) ** 2
    mask = original & (np.round(gain[..., None, None] * strength, 14) > prior.PRICE)
    if (mask.sum(-1) > 12).any():
        raise ValueError("Excessive budget")
    pre = prior.Q + (1 - 2 * prior.Q) * prob
    prediction = np.stack(
        [
            np.where(mask, z + (1 - 2 * z) * prob, pre)
            for z in np.moveaxis(post, -1, 0)[..., None, None]
        ]
    )
    for here, old in ((0, 2), (2, 4)):
        np.testing.assert_array_equal(v["mask"][old, :, 0], mask[here])
        np.testing.assert_array_equal(
            v["prediction"][:, old, :, 0], prediction[:, here]
        )
    return {
        "grid": GRID,
        "prob": prob,
        "original": original,
        "rate": rate,
        "benefit": b,
        "regret": regret,
        "selected": chosen,
        "mask": mask,
        "prediction": prediction,
    }


def report():
    import rtm_discount_audit as audit

    v = io.load(prior.DEST, PINS[5909])
    rows = freeze(v)
    error = audit.verify(rows["prob"], rows["original"], rows["benefit"])
    if not 0 <= error <= 1e-12:
        raise ArithmeticError("Model regret audit failed")
    return {
        "run": 5912,
        "registration": REG,
        "source": PINS[5909],
        "auditError": float(error),
        "policies": POLICY,
        "axes": "benefit/regret=stable or independent,lambda index,suite,model,arm. selected=policy,suite,model,arm. mask=policy,history error count,suite,model,arm,orientation,item. prediction prepends report.",
    }, rows


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    io.save(DEST, *report())
