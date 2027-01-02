"""R7351. Correct the signs once, then use only pre-probe rule evidence."""

from math import comb

import numpy as np
import rtm_repair_ruleprobe_policy as prior
import rtm_repair_ruletrust_policy as trust
from rtm_repair_reweigh_check import read

io, PINS = trust.io, trust.PINS
REG = "419619bcb7c864af836825a33d5cd92efa6f72a1"
EPS = 1e-12


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-ruleonce-{label}.json"


DEST = file(7351, "policy")
SOURCES = (7339, 7340, 7341, 7342, 7348)


def fit(n):
    p, e = trust.ENV.T
    w = (1 - p) / 3
    bins = trust.BINS
    valid = bins.sum(1) <= n
    j, k = bins[valid].T
    counts = np.stack([n - j - k, j, k], 1)
    coeff = np.array([comb(n, a) * comb(n - a, b) for a, b in zip(j, k, strict=True)])
    rates = np.stack((p * (1 - e) + w * e, p * e + w * (1 - e), 2 * w))
    law = coeff[:, None] * np.exp(counts @ np.log(rates))
    np.testing.assert_allclose(law.sum(0), 1, atol=EPS, rtol=0)
    avg = trust.posterior(n)[1][valid]
    levels = np.arange(251) / 1000
    gain = ((avg > levels[:, None] + EPS) @ law) * (w * (1 - e) - p * e)
    feasible = gain.min(1) >= -0.005 - EPS
    mean = gain.mean(1)
    i = np.flatnonzero(feasible & (mean >= mean[feasible].max() - EPS))[-1]
    return levels[i], gain[i]


def restrict(old):
    thresholds, gain = map(np.stack, zip(*(fit(i) for i in range(16)), strict=True))
    valid = (old["category"][:, 0, 0] != 3).astype(int)
    n = valid.sum() - valid
    allowed = old["advantage"] > thresholds[n, None] + EPS
    # On split observations, always correct the mismatched side.
    z = old["state"]
    limited = np.where(allowed[:, None, None, :], z[..., 2], z[..., 1])
    return {
        "threshold": thresholds,
        "gain": gain,
        "state": np.concatenate([z, limited[..., None]], -1),
    }


def direct(d, x):
    rel, _, case, _ = read(d, x["hidden"])
    a = rel[1:5]
    b = (case[5:9, :, 0] - case[5:9, :, 1]) * (1 - abs(a)) / 2
    f = a + b
    z = d["score"][0]
    residual = (1 - abs(z)) * f
    margin = prior.gain.base.margin(x["logits"][0])
    u, v = np.array(prior.gain.PAIRS).T

    def grid(left, right):
        return margin[:, None] + left[..., None] * u + right[..., None] * v

    table = np.concatenate(
        [
            grid(a, b),
            grid(z, residual),
            grid(z, f),
            z[..., None],
            (z + residual)[..., None],
        ],
        -1,
    )
    return prior.gain.base.vote(table).astype(np.int8)


def inputs():
    d, x = prior.inputs()
    return d, x, io.load(prior.DEST, PINS[7342]), io.load(trust.DEST, PINS[7348])


def report():
    d, x, original, old = inputs()
    raw = original["raw"].copy()
    for i, model in enumerate(x):
        raw[i, ..., 6:] = direct(d, model)[:, None]
    return {
        "run": 7351,
        "registration": REG,
        "sources": [PINS[n] for n in SOURCES],
        "layout": "R7342 methods 0:6 unchanged. All 245 direct choices use pre-inspection z at the corrected history state. R7348 policies plus one designed under a bound on the probability of two correct labels.",
    }, {"raw": raw, "passed": original["passed"], **restrict(old)}


if __name__ == "__main__":
    io.save(DEST, *report())
