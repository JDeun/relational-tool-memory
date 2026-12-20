"""R5938. Decide whether to inspect another request before seeing its response."""

import numpy as np
import rtm_exemplar_plan as p

REG = "4eb2868d6634ee439bd0c2636b4e15cd47a27b68"
fit = p.fit
PRICE = 0.04
DEST = p.source.file(5938, "inspection-plan")
BASIS = ("off", "base")
RULES = ("skip", "always", "selected")


def information(scores, rate):
    if (
        scores.ndim != 5
        or scores.shape[-3:] != (4, 2, 6)
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Need one report-independent prior on six allocations")
    np.testing.assert_array_equal(scores[..., 0, :], scores[..., 1, :])
    prior = fit.forecasts(scores, 0.5)
    updated = fit.forecasts(scores, rate)
    h = scores[..., 0, :]
    w = np.exp(h - h.max(-1, keepdims=True))
    law = w / w.sum(-1, keepdims=True)
    # Probability of a positive answer to the one selected inspection.
    positive = (law * fit.HYP.T).sum(-1)
    first = rate + (1 - 2 * rate) * positive
    mass = np.stack([first, 1 - first], axis=-1)
    mean = (updated * mass[..., None]).sum(-2)
    np.testing.assert_allclose(mean, prior[..., 0, :], rtol=0, atol=1e-12)
    value = (mass * ((updated - prior) ** 2).sum(-1)).sum(-1)
    # Independent calculation via the change in posterior Bernoulli variances.
    baseline = (mean * (1 - mean)).sum(-1)
    residual = (mass * (updated * (1 - updated)).sum(-1)).sum(-1)
    np.testing.assert_allclose(value, baseline - residual, rtol=0, atol=1e-12)
    return prior, updated, mass, value


def prepare(v):
    logits = v["score"]
    pooled = {}
    for j in (4, 7):
        rows = [information(logits[:, j], q) for q in fit.Q]
        for name, items in zip(
            ("prior", "posterior", "mass", "value"),
            zip(*rows, strict=True),
            strict=True,
        ):
            pooled.setdefault(name, []).append(np.stack(items, axis=1))
    a = {name: np.stack(rows, axis=1) for name, rows in pooled.items()}
    choose = a["value"] > PRICE
    if choose[:, :, 2].any():
        raise ValueError("Uninformative inspection")
    a["mask"] = np.stack([np.zeros_like(choose), np.ones_like(choose), choose], axis=2)
    # Hold all five shared features and their coefficients fixed. Append
    # only one old coefficient, rescaled by the common off temperature.
    ref = logits[:, 4]
    temperature = v["choice"][:, 4, 1]
    blended = []
    for j in range(7):
        if j == 4:
            blended.append(ref)
            continue
        z = v["features"][:, 16:, ..., 5 + (j if j < 4 else j - 1)]
        centered = z - z.mean(-1, keepdims=True)
        beta = v["coef"][:, j, 5] / v["rms"][:, j, 5]
        blended.append(ref + (temperature * beta)[:, None, None, None, None] * centered)
    a["score"] = np.stack(blended, axis=1)
    after = [fit.forecasts(a["score"], q) for q in fit.Q[:2]]
    after.append(np.broadcast_to(a["prior"][:, 0:1, 2], after[0].shape))
    a["after"] = np.stack(after, axis=2)
    np.testing.assert_allclose(
        a["after"][:, 4], a["posterior"][:, 0], rtol=0, atol=1e-12
    )
    return a


def report():
    v = p.io.load(p.DEST, p.PINS[5934])
    return {
        "run": 5938,
        "registration": REG,
        "source": p.PINS[5934],
        "rates": fit.Q,
        "arms": fit.ARMS[:7],
        "basis": BASIS,
        "rules": RULES,
        "axes": "value=model,prior,noise,tool,inspection. mask inserts rule before noise. prior and posterior append report,remaining item. after=model,arm,noise,tool,inspection,report,remaining.",
    }, prepare(v)


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p.io.save(DEST, *report())
