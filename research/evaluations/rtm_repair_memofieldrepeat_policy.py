"""R7816. Count incidents, copies, or corrupted source IDs before trusting a report."""

from itertools import product

import numpy as np
import rtm_repair_memofieldaudit_policy as audit

prior = audit.prior
io, PINS = prior.io, prior.PINS
QUALITY, DRIFT = audit.QUALITY, audit.DRIFT
REG = "94deaf0a0a0d1ec6a5fe7c527b301e1c6ca0aca7"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memofieldrepeat-{label}.json"


DEST = file(7816, "policy")
NAMES = (
    "unique",
    "all copies",
    "always",
    "balanced copies",
    "12 independent",
    "unique stale",
    "copies stale",
    "split id",
)


def probabilities(weights, rates):
    """Convolve the joint mass of replicated Bernoulli trials."""
    n = sum(weights)
    mass = np.zeros((n + 1, len(rates)))
    for outcome in product((0, 1), repeat=len(weights)):
        k = sum(a * b for a, b in zip(outcome, weights, strict=True))
        mass[k] += np.prod([rates if bit else 1 - rates for bit in outcome], axis=0)
    return mass


def integrate(f, weights):
    n = sum(weights)
    at = audit.threshold(f, n)
    changed = probabilities(weights, DRIFT)
    correct = probabilities(weights, QUALITY / 20)
    tails = correct[::-1].cumsum(0)[::-1]
    return np.clip(np.einsum("...kj,ki->...ij", tails[at], changed), 0.0, 1.0)


def policy(x):
    m = x["margins"]
    if m.shape != (2, 64, 2, 2, 3) or not np.isfinite(m).all():
        raise ValueError("Need three selectors")
    f = np.minimum(abs(m), 1.0)
    unique = integrate(f, (1, 1, 1))
    copies = integrate(f, (8, 3, 1))
    accept = np.stack(
        [
            unique,
            copies,
            np.ones_like(unique),
            integrate(f, (4, 4, 4)),
            audit.integrate(f, 12),
            unique[..., ::-1],
            copies[..., ::-1],
            integrate(f, (2, 1, 1)),
        ],
        -1,
    )
    return {"accept": accept, "quality": QUALITY, "drift": DRIFT}


def report():
    return {
        "run": 7816,
        "registration": REG,
        "sources": [PINS[7810]],
        "methods": NAMES,
        "layout": "Probability of accepting the recheck. Model, tool, language, request, selector, drift, true reliability, policy. History has three independently audited incidents with duplicate reports except the 12-independent control.",
    }, policy(io.load(prior.DEST, PINS[7810]))


if __name__ == "__main__":
    io.save(DEST, *report())
