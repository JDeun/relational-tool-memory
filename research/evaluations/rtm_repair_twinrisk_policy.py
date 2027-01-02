"""R7222. Learn marginal inspection reliability at a fixed disagreement rate."""

from math import comb

import numpy as np
import rtm_repair_repeattrust_policy as trust

io, PINS, old = trust.io, trust.PINS, trust.old
REG = "35265305aa426201e506063f2dd524a23aa50182"
PROB = np.array([0.10, 0.125, 0.20, 0.275, 0.30, 0.35])
COUNT = np.array([(k, l) for k in range(17) for l in range(17 - k)])
METHODS = ("fixed", "disagreement", "joint", "smoothed")


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-twinrisk-{label}.json"


DEST = file(7222, "policy")


def calibrate():
    # First draw mismatches. Conditional on agreement, both calls can be wrong.
    k, l = COUNT.T
    coeff = np.array([comb(16, int(a)) * comb(16 - int(a), int(b)) for a, b in COUNT])
    bad = (PROB[:, None] - 0.08) / 0.84
    mass = coeff * 0.16**k * 0.84 ** (16 - k) * bad**l * (1 - bad) ** (16 - k - l)
    priors = [0, 2, 4]
    weights = mass[priors]
    estimate = (PROB[priors] @ weights) / weights.sum(0)
    return mass, estimate


def decide(q, matches, copy):
    if (
        q.shape != (4, 16)
        or matches.shape != (4, 2, 2, 16)
        or copy.shape != (17,)
        or not np.isin(matches, (-1, 1)).all()
        or not all(((a >= 0) & (a <= 1)).all() for a in (q, copy))
    ):
        raise ValueError("Invalid target signals or calibration map")
    mass, estimate = calibrate()
    k, l = COUNT.T
    fixed = np.full(len(k), 0.2)
    prob = np.stack([fixed, fixed, estimate, 0.08 + 0.84 * (l + 0.5) / (17 - k)], 1)
    # Each off-diagonal probability is .08 except for the original k-only model.
    mismatch = np.full_like(prob, 0.08)
    mismatch[:, 1] = 0.16 * (1 - copy[k])
    prob, mismatch = prob[..., None, None], mismatch[..., None, None]
    state = np.zeros((len(k), 4, 2, 2, 2, 4, 16), np.int8)
    for w, v, b, t in np.ndindex(4, 2, 2, 2):
        first = matches[w, v, b, :, None] != old.H[:, v]
        second = matches[w, 1 - v, t, :, None] != old.H[:, 1 - v]
        likelihood = np.where(
            first != second,
            mismatch,
            np.where(first, prob - mismatch, 1 - prob - mismatch),
        )
        joint = old.prior(q[w]) * likelihood
        norm = joint.sum(-1, keepdims=True)
        joint = np.where(norm == 0, likelihood * np.array([7, 1, 1, 1]), joint)
        posterior = joint / joint.sum(-1, keepdims=True)
        edit = np.where(posterior @ (old.H == 1) >= 0.5 - old.EPS, 1, -1)
        outcome = edit * old.H[w]
        state[:, w, v, b, t] = np.all(outcome[..., None, :] == old.H, axis=-1).argmax(
            -1
        )
    return {"mass": mass, "estimate": prob[..., 0, 0], "state": state}


def report():
    f = io.load(trust.DEST, PINS[7207])
    cal = io.load(old.cal.DEST, PINS[7159])
    if not np.array_equal(
        cal["matches"][0], np.broadcast_to(np.array([1, -1])[None, :, None], (2, 2, 16))
    ):
        raise ValueError("Missing identifiable signs on known controls")
    result = decide(f["q"], f["matches"], cal["estimate"][1])
    if not np.array_equal(
        result["state"][..., 1, :], f["state"][COUNT[:, 0], ..., 6, :]
    ):
        raise ValueError("The k-only reader changed")
    return {
        "run": 7222,
        "registration": REG,
        "sources": [PINS[n] for n in (7159, 7207)],
        "methods": METHODS,
        "rates": PROB.tolist(),
        "layout": "Rows in ascending k then l, with k discordant pairs and l jointly wrong pairs among 16 controls. All methods share responses. Only three anchor error rates enter the fitted marginal posterior.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
