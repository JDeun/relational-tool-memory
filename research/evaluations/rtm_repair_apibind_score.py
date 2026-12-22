"""R7415. Test transfer using the pre-specified R7409 thresholds and comparisons."""

import numpy as np
import rtm_repair_apibind_policy as p
import rtm_repair_keybudget_score as prior

io, PINS, src = p.io, p.PINS, p.src
LOCK = "1188b74867558828f654e67a5c99399ce69af8e42681acf71ef31ce80b36ed54"
COMMIT = "03201fabc0030db1e44dda47d6ba2644c974e851"
DEST = src.file(7415, "score")


def domains(points):
    if points.shape != (2, 32, 6):
        raise ValueError("Expected equal numeric and text halves")
    return points.reshape(2, 2, 16, 6).mean(2) / 32


def evaluate(route, z, truth, ref):
    r = prior.evaluate(route, z, truth, ref)
    neutral = z["prior"][:, 32:, :, 0]
    np.testing.assert_array_equal(neutral[:, :, 0], neutral[:, :, 1])
    return {**r, "domains": domains(r["points"]), "neutral": np.full(2, 0.5)}


def report():
    if LOCK != PINS[7414]:
        raise ValueError("Mismatched frozen predictions")
    route = io.load(src.DEST, PINS[7411])["route"]
    truth = io.load(src.prior.DEST, PINS[7369])["truth"]
    ref = io.load(p.base.DEST, PINS[7402])
    return {
        "run": 7415,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7369, 7402, 7411, 7414)],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "R7409 matched two-call metrics. Domains: numeric/collections then text. Both numbers equally likely per event, neutral key-invariant.",
    }, evaluate(route, io.load(p.DEST, LOCK), truth, ref)


if __name__ == "__main__":
    io.save(DEST, *report())
