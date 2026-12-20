"""R5940. Cross-check purchase values via covariances and independently price each scenario."""

import numpy as np
import rtm_exemplar_inspection as inspection
import rtm_identifier_verify as replay

plan = inspection.plan
p = plan.p


def check_values(a, v):
    # Var(E[Y_j | noisy Y_i]) = Cov(Y_j, noisy Y_i)^2 / Var(noisy Y_i).
    h = np.take(v["score"], [4, 7], axis=1)[..., 0, :]
    prior = np.exp(h - h.max(-1, keepdims=True))
    prior /= prior.sum(-1, keepdims=True)
    means = prior @ p.fit.HYP
    measured = []
    for i, other in enumerate(p.fit.OTHER):
        joint = prior[..., i, :] @ (p.fit.HYP[:, other] * p.fit.HYP[:, i, None])
        covariance = joint - means[..., i, i, None] * means[..., i, other]
        q = np.array(p.fit.Q)[None, None, :, None]
        rate = q + (1 - 2 * q) * means[..., i, i][:, :, None]
        measured.append(
            (1 - 2 * q) ** 2 * (covariance**2).sum(-1)[:, :, None] / (rate * (1 - rate))
        )
    value = np.stack(measured, axis=-1)
    np.testing.assert_allclose(value, a["value"], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(value > plan.PRICE, a["mask"][:, :, 2])


def direct(before, after, mask, y):
    # Recalculate each forecast using the actual observed message at that position.
    cost = np.zeros((2, 3, 24))
    for i, t, k in np.ndindex(4, 24, 3):
        targets = np.delete(y[t], i)
        q = p.fit.Q[k]
        for f in (0, 1):
            mass = 1 - q if f == int(not y[t, i]) else q
            buy = mask[:, k, t, i]
            prob = np.where(buy[:, None], after[:, k, t, i, f], before[:, k, t, i, f])
            cost[:, k, t] += (
                mass * (((prob - targets) ** 2).sum(-1) + buy * plan.PRICE) / 12
            )
    return cost


def main():
    for n, mod in ((5938, plan), (5939, inspection)):
        replay.compare(mod.DEST, p.PINS[n], mod.report()[1])
    a = p.io.load(plan.DEST, p.PINS[5938])
    check_values(a, p.io.load(p.DEST, p.PINS[5934]))
    r = p.io.load(inspection.DEST, p.PINS[5939])
    y = p.io.load(inspection.original.DEST, p.PINS[5936])["truth"]
    for j, k in np.ndindex(2, 3):
        res = direct(a["prior"][:, j], a["posterior"][:, j], a["mask"][:, j, k], y)
        np.testing.assert_allclose(res, r["tool"][:, j, k], rtol=0, atol=1e-12)
    for j, k in np.ndindex(7, 2):
        res = direct(a["prior"][:, 0], a["after"][:, j], a["mask"][:, 0, k + 1], y)
        np.testing.assert_allclose(res, r["armTool"][:, j, k], rtol=0, atol=1e-12)
    print(
        "Verified",
        a["value"].size,
        "values and",
        r["tool"].size + r["armTool"].size,
        "tool costs.",
    )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    main()
