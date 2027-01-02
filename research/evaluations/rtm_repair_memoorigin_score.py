"""R8132. Evaluate provenance sharing before and after one exact observation."""

import rtm_repair_memoorigin_policy as p
from rtm_repair_memoorigin_metrics import metrics

io, PINS = p.io, p.PINS
LOCK = "58efa3462fb74226371827b47b9180f25ce2c9c4159661c6967cd54874ad22f1"
COMMIT = "0cf3734d1ff807b0744dc0cfb21b9a626734605e"
DEST = p.file(8132, "score")


def report():
    if PINS[8131] != LOCK:
        raise ValueError("Expected locked predictions")
    h = io.load(p.DEST, LOCK)
    shared, latent, _, _, changes = p.env()
    truth = 2 * changes[..., 0] + changes[..., 1]
    return {
        "run": 8132,
        "registration": p.REG,
        "sources": [LOCK],
        "policies": p.POLICIES,
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Independent origins, shared origins, then both. Report natural log loss before review, joint state accuracy before and after, rejected observations and corrected joint outcomes. Primary bootstrap reselects between individual and full pooling.",
    }, dict(shared=shared, latent=latent, truth=truth, **metrics(truth, shared, h))


if __name__ == "__main__":
    io.save(DEST, *report())
