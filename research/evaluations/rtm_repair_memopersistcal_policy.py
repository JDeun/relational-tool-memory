"""R7939. Calibrate the same three profile choices for every frozen reader."""

import numpy as np
import rtm_repair_memoparallel_data as src
from rtm_repair_memoreviseorder_policy import RATES, law

io, PINS = src.io, src.PINS
REG = "bdbc6cad149662fe7b96ba798cd3fae83cffd80c"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memopersistcal-{label}.json"


DEST = file(7939, "policy")


def grid(z):
    v = z["vote"]
    if v.shape != (2, 3, 64, 2, 2, 2, 9) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Invalid profiles")
    np.testing.assert_array_equal(z["rates"], RATES)
    raw = v.reshape(2, 3, 16, 8, 2, 2, 9).mean(3)
    out = np.zeros((2, 16, 5, 9, 3))
    e, f = RATES.T
    for t, h, j in np.ndindex(2, 2, 2):
        mass = (e if h != t else 1 - e) * (f if j != t else 1 - f) / 2
        score = (1 + (1 - 2 * t) * raw[:, :, :, h, j, :]) / 2
        out += np.einsum("mpfr,s->mfsrp", score, mass)
    return out


def select(accuracy):
    likelihood = np.einsum("is,js->ijs", law(12, RATES[:, 0]), law(12, RATES[:, 1]))
    posterior = likelihood / likelihood.sum(-1, keepdims=True)
    value = np.einsum("ijs,msrp->mijrp", posterior, accuracy)
    best = value >= value.max(-1, keepdims=True) - 1e-12
    best[..., 0] &= ~best[..., 1]
    best[..., 2] &= ~best[..., 1]
    choice = best / best.sum(-1, keepdims=True)
    mix = np.einsum("ijs,mijrp->msrp", likelihood, choice)
    np.testing.assert_allclose(mix.sum(-1), 1, atol=1e-12, rtol=0)
    return choice, mix


def policy(dev):
    acc = grid(dev).mean(1)
    choice, mix = select(acc)
    return {"accuracy": acc, "choice": choice, "mix": mix, "rates": RATES}


def report():
    return {
        "run": 7939,
        "registration": REG,
        "sources": [PINS[7921]],
        "layout": "Model, true rate pair, reader, profile. Choice uses two counts instead of the pair index. All profiles chosen using development predictions only, uniform known grid of rate pairs.",
    }, policy(io.load(src.file(7921, "policy"), PINS[7921]))


if __name__ == "__main__":
    io.save(DEST, *report())
