"""R7834. Transfer reliability estimates without passing the actual rates to the gate."""

import numpy as np
import rtm_repair_memocalc_data as src
import rtm_repair_memofieldshift_policy as prior

io, PINS = src.io, src.PINS
REG = "36c50814a06ab45f02569ead73ab0a7085e03ce0"


def file(n, label):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memocalcaudit-{label}.json"


DEST = file(7834, "policy")
DRIFT = prior.DRIFT
QUALITY = prior.QUALITY / 20
NAMES = (
    "mixed",
    "pooled",
    "recent",
    "shared",
    "separate",
    "known",
    "old",
    "new",
    "always joint",
    "always probe",
    "mixed without common",
)


def policy(scores):
    if scores.shape != (9, 5, 8) or not np.isfinite(scores).all():
        raise ValueError("Unexpected posterior table")
    q = scores[..., [0, 1, 2, 5, 6]]
    old = 1 - np.minimum(0.5, (1 + np.arange(13)) / 14)
    take = q[:, :, None, :] + 1e-12 >= old[:, None]
    law = prior.audit.law
    early = np.stack([law(8, QUALITY), law(8, QUALITY[::-1])])
    late = law(4, QUALITY)
    changed = law(12, DRIFT)
    probability = np.einsum(
        "ijkm,riq,jq,kd->rdqm", take, early, late, changed, optimize=True
    )
    known = np.broadcast_to(QUALITY >= 1 - DRIFT[:, None], probability.shape[:-1])
    accept = np.concatenate(
        (probability, np.stack([known, np.zeros_like(known), np.ones_like(known)], -1)),
        -1,
    )
    return {
        "accept": np.clip(accept, 0, 1),
        "drift": DRIFT,
        "quality": QUALITY,
        "threshold": take,
    }


def report():
    scores = io.load(prior.DEST, PINS[7819])["estimates"]
    return {
        "run": 7834,
        "registration": REG,
        "sources": [PINS[7819]],
        "policies": NAMES,
        "layout": "First eight policies store probability of accepting recent evidence without a shared explanation. Regime, drift, quality, policy. The last three are fixed controls.",
    }, policy(scores)


if __name__ == "__main__":
    io.save(DEST, *report())
