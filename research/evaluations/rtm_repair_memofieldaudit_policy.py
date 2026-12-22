"""R7813. Estimate verification reliability and drift from the same finite past audits."""

from math import comb

import numpy as np
import rtm_repair_memofieldcheck_policy as prior

io, PINS = prior.io, prior.PINS
REG = "30a44e97b4f5ab828217cf1fd9567ec011fdace8"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofieldaudit-{label}.json"


DEST = file(7813, "policy")
QUALITY = np.arange(11, 20, 2)
DRIFT = np.array([0.0, 0.25])
NAMES = (
    "audit 12",
    "always",
    "never",
    "known",
    "flat 12",
    "reverse 12",
    "audit 4",
    "audit 48",
)


def law(n, p):
    return np.array([comb(n, k) * p**k * (1 - p) ** (n - k) for k in range(n + 1)])


def threshold(strength, n):
    # The policy receives the two counts, never the hidden rates. Expressing
    # the comparison in integers preserves exact boundary ties at strength 1.
    k = np.arange(n + 1)
    required = strength[..., None] * np.maximum(n - 2 * k, 0)
    return np.searchsorted(2 * k - n, required, side="left")


def integrate(strength, n):
    at = threshold(strength, n)
    result = np.empty((*strength.shape, 2, 5))
    for j, quality in enumerate(QUALITY):
        mass = law(n, quality / 20)
        tail = mass[::-1].cumsum()[::-1]
        for i, rate in enumerate(DRIFT):
            result[..., i, j] = tail[at] @ law(n, rate)
    return np.clip(result, 0.0, 1.0)


def policy(x):
    m = x["margins"]
    if m.shape != (2, 64, 2, 2, 3) or not np.isfinite(m).all():
        raise ValueError("Need three selectors")
    f = np.minimum(abs(m), 1.0)
    observed = integrate(f, 12)
    known = (2 * QUALITY - 20) >= f[..., None, None] * np.array([20, 10])[:, None]
    # Posterior mean >= 3/4 with n=12 requires ten correct reports.
    flat = np.asarray([law(12, q / 20)[10:].sum() for q in QUALITY])
    one = np.ones_like(observed)
    accept = np.stack(
        [
            observed,
            one,
            one * 0,
            known,
            one * flat,
            observed[..., ::-1],
            integrate(f, 4),
            integrate(f, 48),
        ],
        -1,
    )
    return {"accept": accept, "quality": QUALITY, "drift": DRIFT}


def report():
    return {
        "run": 7813,
        "registration": REG,
        "sources": [PINS[7810]],
        "methods": NAMES,
        "layout": "Acceptance probabilities integrated over the joint audit counts. Model, tool, language, request, selector, drift, true reliability, policy. Hidden rates enter only the history distribution except for the explicitly known comparator.",
    }, policy(io.load(prior.DEST, PINS[7810]))


if __name__ == "__main__":
    io.save(DEST, *report())
