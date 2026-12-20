"""Six possible relationships, a noisy inspection, and a shared purchase budget."""

import numpy as np
import rtm_exemplar_fit as fit
import rtm_reliance_filter as trust

ARMS = (
    "joint",
    "permutation",
    "unit",
    "opposite",
    "off",
    "external",
    "differential",
    "base",
    "baseTuned",
    "baseOwn",
    "tunedOwn",
)
TUNE = np.array([0.0, -0.25, 0.25, -0.5, 0.5, -1.0, 1.0, -2.0, 2.0])
BETA = np.array([0.0, 0.25, 0.5, 1.0, 2.0, 4.0, 8.0])
PRICE = 0.04


def softmax(logits):
    shift = logits - logits.max(-1, keepdims=True)
    exp = np.exp(shift)
    return exp / exp.sum(-1, keepdims=True)


def split(scores, shift):
    """scores=tool by hypothesis, shift=tool by item by report by hypothesis."""
    if (
        scores.ndim != 2
        or scores.shape[1] != 6
        or shift.shape != (len(scores), 4, 2, 6)
        or not np.isfinite(scores).all()
        or not np.isfinite(shift).all()
    ):
        raise ValueError("Need finite scores and six assignments")
    p = softmax(scores)
    first = p @ fit.HYP
    pre = first[:, fit.OTHER]
    compatible = fit.HYP.T[:, None, :] == np.array([1, 0])[:, None]
    logits = scores[:, None, None, :] + shift
    distribution = softmax(np.where(compatible, logits, -np.inf))
    cond = np.einsum("tifh,hij->tifj", distribution, fit.HYP[:, fit.OTHER])
    np.testing.assert_allclose(
        cond.sum(-1), np.broadcast_to([1, 2], cond.shape[:3]), atol=1e-12, rtol=0
    )
    return pre, first, cond


def posterior(first, rate):
    # First message posterior for either possible report. No outcome is used.
    p = np.asarray(first, float)
    q = np.asarray(rate, float)
    if not ((0 <= p) & (p <= 1)).all() or not ((0 <= q) & (q <= 1)).all():
        raise ValueError("Invalid probability")
    likelihood = np.stack([1 - q, q], axis=-1)
    yes = p[..., None] * likelihood
    no = (1 - p[..., None]) * likelihood[..., ::-1]
    mass = yes + no
    # At a zero-probability report under a purportedly perfect channel, take
    # the limit of a strictly positive prior, without a new numerical cutoff.
    w = np.divide(
        yes, mass, out=np.broadcast_to(likelihood, mass.shape).copy(), where=mass > 0
    )
    return w, mass


def mix(cond, w):
    return (
        w[..., None] * cond[..., 0, None, :]
        + (1 - w[..., None]) * cond[..., 1, None, :]
    )


def loss(scores, shift, y):
    if y.shape != (24, 4) or y.dtype != bool or not (y.sum(1) == 2).all():
        raise ValueError("Use only the 24 earlier calibration tools")
    _, first, cond = split(scores, shift)
    losses = []
    for rate in (0.0, 0.25):
        weight, _ = posterior(first, rate)
        pred = mix(cond, weight)
        err = np.square(pred - y[:, fit.OTHER][:, :, None]).mean(-1)
        prob = np.where(y[..., None] == [True, False], 1 - rate, rate)
        losses.append((prob * err).sum(-1).mean())
    return np.mean(losses)


def shifts(v):
    # Display-order effect, expressed in the original message basis.
    y = fit.margin(v["logits"].swapaxes(4, 5))
    actual = (y - y[..., 4:5]).transpose(4, 0, 1, 2, 3)
    step = v["step"]
    projected = v["projected"][:, fit.OTHER][:, :, None]
    linear = step * v["sensitivity"]
    gradient = step * projected
    extras = np.stack([(x[..., 0] - x[..., 1]) / 2 for x in (linear, gradient)])
    moves = np.concatenate([actual, extras], axis=0)
    delta = np.einsum("atifj,hij->atifh", moves, fit.SIGN[:, fit.OTHER])
    return moves, delta


def prior_score(z, archived, i, j):
    k = 5 if j == 4 else 1
    f = z[:, :, :k]
    std = archived["rms"][i, j, :k]
    coeff = archived["coef"][i, j, :k]
    temp = archived["choice"][i, j, 1]
    prior = ((f - f.mean(1, keepdims=True)) / std @ coeff) * temp
    old = archived["score"][i, j]
    np.testing.assert_allclose(
        np.broadcast_to(prior[16:40, None, None, :], old.shape), old, atol=1e-12, rtol=0
    )
    return prior


def calibrate(full, base, delta, y):
    if (
        full.shape != (64, 6)
        or base.shape != full.shape
        or delta.shape != (7, 64, 4, 2, 6)
        or np.any(delta[4])
        or not np.isfinite(delta).all()
    ):
        raise ValueError("Changed registered arms")
    dev = slice(16, 40)
    err = np.array([[loss(full[dev], r[dev] * s, y) for s in TUNE] for r in delta])
    scale = TUNE[err.argmin(-1)]
    error = np.array([loss(base[dev] * s, delta[4, dev], y) for s in BETA])
    beta = BETA[error.argmin()]
    prior = np.stack([full] * 7 + [base, base * beta] * 2)
    extra = np.concatenate(
        [delta * scale[:, None, None, None, None], np.zeros((4, 64, 4, 2, 6))]
    )
    out = [split(z[40:], e[40:]) for z, e in zip(prior, extra, strict=True)]
    pre, first, cond = map(np.stack, zip(*out, strict=True))
    return {
        "prior": pre,
        "positive": first,
        "conditional": cond,
        "scale": scale,
        "beta": np.asarray(beta),
        "validation": err,
        "betaLoss": error,
    }


def freeze(params):
    h = trust.policies()
    rate = h["estimate"][:, :, None, None]
    tables, mask, benefit = [], [], []
    for j in range(len(ARMS)):
        w, mass = posterior(params["positive"][j], rate)
        tables.append(w)
        if j < 9 and j != 4:
            continue
        # Score the *pre-write* inspection only. One common schedule for
        # every method except the two separately declared own-schedule controls.
        p = params["prior"][j]
        cond = params["conditional"][j]
        post = mix(cond, w)
        value = (mass[..., None] * (post - p[..., None, :]) ** 2).sum((-2, -1))
        value = np.where(rate == 0.5, 0.0, value)
        benefit.append(value)
        mask.append(value > PRICE)
    value = np.stack(benefit)[[0] * 9 + [1, 2]]
    selected = np.stack(mask)[[0] * 9 + [1, 2]]
    if selected[:, 6].any():
        raise ValueError("Uninformative purchase")
    return {"weight": np.stack(tables), "mask": selected, "value": value}
