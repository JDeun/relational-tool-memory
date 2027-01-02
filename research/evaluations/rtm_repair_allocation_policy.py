"""R6509. Balance expected recheck cost within each request and environment."""

import numpy as np
import rtm_repair_recheck_score as prev

io = prev.io
PINS = prev.PINS
REG = "64ab14d0f64e549a889c3e3fc15d8d6b9753cd2d"
RULES = ("impact", "constant", "combined", "constantConflict")


def file(n, key):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-allocation-{key}.json"


DEST = file(6509, "policy")


def allocate(inspection):
    primary = inspection[0]
    p = primary.sum(-1)
    conflict = inspection[3].sum(-1)
    source = inspection[6]
    if not np.isin(conflict, [0, 1]).all() or (conflict.sum(-1) != 2).any():
        raise ValueError("Expected two conflicts per four signs")
    if not np.isin(source, [0, 1]).all() or (source.sum(-1) != 1).any():
        raise ValueError("Expected a single candidate source")
    np.testing.assert_allclose(
        p, np.broadcast_to(p[..., :1], p.shape), atol=1e-12, rtol=0
    )
    constant = np.broadcast_to(p.mean((-1, -2), keepdims=True), p.shape)

    def prioritize(z):
        return (2 * z - 1 + conflict).clip(0, 1)

    weights = np.stack([p, constant, prioritize(p), prioritize(constant)])
    out = weights[..., None] * source
    np.testing.assert_allclose(out[0], primary, atol=1e-12, rtol=0)
    np.testing.assert_allclose(weights[2].mean(-1), p.mean(-1), atol=1e-12, rtol=0)
    return out


def report():
    q = io.load(prev.policy.DEST, PINS[6504])["inspect"]
    out = np.stack([allocate(m) for m in q])
    cost = out.sum(-1).mean((-1, -2))
    error = abs(cost - cost[:, :1])
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    return {
        "run": 6509,
        "registration": REG,
        "sources": [PINS[6504]],
        "rules": RULES,
        "layout": "By model, rule, request, group, draw, observed sign, source. The constants are per-request cost controls using mean predicted probabilities over the available unlabeled history draws.",
    }, {"inspect": out, "cost": cost, "error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
