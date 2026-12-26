"""R5952. Maximize the smaller expected verification gain at two hazards."""

import numpy as np
import rtm_reliance_crossings as prior

p = prior.p
policy = p.policy
DEST = p.data.file(5952, "switch-plan")
BANDS = (0.30, 1.0)
RULES = ("guard", "fixedFilter")


def chances():
    # Infer final-state uncertainty from the filter alone. No labels or
    # evaluation laws are used when constructing the guard.
    nominal = policy.trust.policies()["estimate"][0]
    bad = ((nominal - 0.02) / 0.78 - 0.125) / 0.75
    if not ((bad >= 0) & (bad <= 1)).all():
        raise ValueError("Invalid latent state")
    rates = 0.02 + 0.78 * np.stack([bad, 1 - bad])
    return nominal, rates


def nearest(rates):
    return np.clip(0.5, rates.min(0), rates.max(0))


def optimize(a, b):
    if (
        a.shape != b.shape
        or a.shape[0] != 2
        or not np.isfinite([a, b]).all()
        or (b < 0).any()
    ):
        raise ValueError("Expected two concave gain functions")
    zero = np.zeros_like(a[0])

    def ratio(x, y):
        return np.divide(x, y, out=zero.copy(), where=y != 0).clip(0, 1)

    candidates = np.stack(
        [
            zero,
            np.ones_like(zero),
            ratio(a[0], 2 * b[0]),
            ratio(a[1], 2 * b[1]),
            ratio(a[0] - a[1], b[0] - b[1]),
        ]
    )
    candidates.sort(axis=0)
    gain = ((a[:, None] - b[:, None] * candidates) * candidates).min(axis=0)
    pick = np.argmax(gain, axis=0, keepdims=True)
    return np.take_along_axis(candidates, pick, axis=0)[0], gain.max(0)


def context(v, i, j):
    arm = prior.ARMS[j]
    ref = 4 if arm != 10 else 10
    scores = v["full"][i, 40:] if ref == 4 else v["base"][i, 40:] * v["beta"][i]
    return (
        scores,
        v["prior"][i, arm],
        v["positive"][i, arm],
        v["conditional"][i, arm],
        v["conditional"][i, ref],
    )


def proposal(ctx, q, rates):
    _, base, first, cond, off = ctx
    w, _ = policy.posterior(first, q[:, None, None])
    d = policy.mix(cond, w) - base[..., None, :]
    d[q == 0.5] = 0
    # The joint covariance of true Y_j and the indicator that report is
    # first is (1-2q)*Cov(Y_j,Y_i). Sum over the three non-inspected items.
    cov = first[..., None] * (off[..., 0, :] - base)
    a = (
        2
        * ((d[..., 0, :] - d[..., 1, :]) * cov).sum(-1)
        * (1 - 2 * rates[..., None, None])
    )
    mass = first * (1 - rates[..., None, None]) + (1 - first) * rates[..., None, None]
    mag = (d**2).sum(-1)
    b = mass * mag[..., 0] + (1 - mass) * mag[..., 1]
    return d, a, b


def one(ctx, band):
    nominal, ends = chances()
    rates = np.stack([ends[0], (1 - band) * ends[0] + band * ends[1]])
    q = nearest(rates)
    _, a, b = proposal(ctx, q, rates)
    s, g = optimize(a, b)
    _, aa, bb = proposal(ctx, nominal, rates)
    fixed = (aa - bb).min(0)
    value = np.stack([g, fixed])
    return {
        "reportRate": np.stack([q, nominal]),
        "endRate": rates,
        "strength": np.stack([s, np.ones_like(s)]),
        "gain": value,
        "mask": value > policy.PRICE,
        "linear": a,
        "quadratic": b,
    }


def report():
    v = p.io.load(p.DEST, p.PINS[5946])
    cases = [one(context(v, i, j), band) for i, j in np.ndindex(2, 4) for band in BANDS]
    out = {
        k: np.stack([c[k] for c in cases]).reshape(2, 4, 2, *cases[0][k].shape)
        for k in cases[0]
    }
    return {
        "run": 5952,
        "registration": prior.REG,
        "source": p.PINS[5946],
        "bands": BANDS,
        "rules": RULES,
        "arms": [policy.ARMS[j] for j in prior.ARMS],
        "axes": "mask, strength, gain=model,arm,band,rule,history,tool,inspection. linear and quadratic have endpoint instead of rule. Lower hazard=0.",
    }, out


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Assertions required")
    p.io.save(DEST, *report())
