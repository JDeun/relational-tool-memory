"""R1726. Feasibility of the sealed forecasts under any binary labels."""

import json

import numpy as np
import rtm_trust_cause_reply_commitment as seal
import torch
from rtm_trust_cause_reply_bound import paired


def envelope(base, internal, other, mass):
    assert base.shape == internal.shape == other.shape == mass.shape
    assert (mass >= 0).all()
    np.testing.assert_allclose(mass.sum((0, 1)), 1, rtol=0, atol=1e-12)
    rows = []
    for y in (0, 1):
        fixed = (other - y) ** 2 - (internal - y) ** 2
        shared = paired(y, base, internal, other)
        # With a binary label, loss is monotone along a probability segment.
        selective = np.maximum(fixed, (other - y) ** 2 - (base - y) ** 2)
        assert (shared >= fixed - 1e-12).all()
        rows.append(
            np.stack([(mass * v).sum((0, 1)) for v in (fixed, shared, selective)])
        )
    lo, hi = rows
    return dict(zip(("fixed", "shared", "selective"), np.maximum(lo, hi), strict=True))


def study():
    items, key, n, _, policy = seal.load()
    mass = sum(seal.hist.event_mass(n, r) for r in seal.hist.REGIMES) / 2
    valid = np.array([e["matched"] for e in items], bool)
    results = {}
    for k in ("updated", "direct", "mixed", "permuted", "rotate", "same_mixed"):
        bounds = envelope(policy["updated"], policy["internal"], policy[k], mass)
        for label, start in (("usual", 0), ("shifted", 4)):
            s = slice(start, start + 4)
            assert valid[s].sum() == 64
            results.setdefault(label, {})[k] = {
                name: float(x[s][valid[s]].mean()) for name, x in bounds.items()
            }
    return {
        "run": 1726,
        "seal": key,
        "primary": "mixture",
        "threshold": 0.0005,
        "perPanel": 4096,
        "upper": results,
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    print(json.dumps(study(), sort_keys=True, indent=2, allow_nan=False))
