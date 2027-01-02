"""R7384. Reuse a past correction decision before a single forward read."""

from math import comb

import numpy as np
import rtm_repair_forwardsource_policy as old
import rtm_repair_ruleonce_policy as prior

io, PINS, src = old.io, old.PINS, old.src
REG = "b7c4d41e9c451fc650116fed2f81fbcd8419fef1"
SOURCES = (7351, 7369, 7372, 7378)
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-forwardguard-{label}.json"


DEST = file(7384, "policy")


def law(env):
    p, b, e = env.T
    if (
        not np.isfinite(env).all()
        or (env < 0).any()
        or (p + b > 1 + EPS).any()
        or (e > 1).any()
    ):
        raise ValueError("Invalid probability")
    j, k = prior.trust.BINS.T
    coeff = np.array([comb(15, x) * comb(15 - x, y) for x, y in zip(j, k, strict=True)])
    rates = np.stack(
        (p * (1 - e) + b * e, p * e + b * (1 - e), np.maximum(0, 1 - p - b)), axis=1
    )
    counts = np.stack((15 - j - k, j, k), axis=1)
    weights = np.prod(rates[:, None, :] ** counts, axis=-1) * coeff
    np.testing.assert_allclose(weights.sum(1), 1, atol=EPS, rtol=0)
    return weights


def environments():
    p, e = prior.trust.ENV.T
    return np.column_stack((p, (1 - p) / 3, e))


def plans(threshold):
    posterior, advantage = prior.trust.posterior(15)
    allow = advantage[:, None] > np.array([0.0, threshold]) + EPS
    return {
        "bins": prior.trust.BINS,
        "threshold": np.asarray(threshold),
        "advantage": advantage,
        "posterior": posterior,
        "allow": allow,
    }


def inputs():
    d, r = old.inputs()
    return d, r, io.load(old.DEST, PINS[7378]), io.load(prior.DEST, PINS[7351])


def freeze(d, r, z, threshold):
    # Two candidate decisions, both derived from the actual first inspection.
    # Previous third-axis method 3 uses no inspection in the final readout.
    rows = np.arange(128)[:, None, None, None]
    slot = d["index"][:, :2] @ np.array([2, 1])
    state = old.update(z["split"], z["aligned"])[slot]
    raw = r["raw"]
    inside = np.stack([x[state, rows] for x in raw[:, :, 0, :, 3]])
    direct = np.sign(d["score"][0])[state, rows].astype(np.int8)
    np.testing.assert_array_equal(z["inside"], inside)
    np.testing.assert_array_equal(z["direct"], direct)
    baseline = raw[..., [0, 3, 5]].transpose(0, 3, 1, 2, 4)
    votes = np.concatenate(
        (baseline, inside, np.broadcast_to(direct, inside.shape)), axis=-1
    )
    return {**plans(threshold), "votes": votes, "passed": r["passed"]}


def report():
    d, x, z, trained = inputs()
    return {
        "run": 7384,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "Other fifteen histories only. Allow by bin for Bayes and R7351 thresholds. Votes model, ticket, archived state, inspection response, method off/past/old active/fixed/inspection/fixed direct/inspection direct.",
    }, freeze(d, x, z, trained["threshold"][15])


if __name__ == "__main__":
    io.save(DEST, *report())
