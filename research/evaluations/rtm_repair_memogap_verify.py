"""R7733. Independent audit gaps, parity forecasts and held-out responses."""

import numpy as np
import rtm_repair_memophase_verify as phase
from rtm_repair_apimemo_verify import _check
from rtm_repair_memodrift_verify import _binary
from rtm_repair_memopairgoal_verify import recount


def _oracle(rate, cause, audited):
    # Within the gap each step contributes its conditional probability of
    # even minus odd parity. Multiplication composes independent changes,
    # including gaps that straddle a switch. Audits replace the state.
    parity = np.array([1, -1, -1, 1])
    bias = np.stack([phase._powers(p)[0, :, 0] @ parity for p in rate])
    factors = bias[np.arange(len(rate))[:, None], cause]
    value = np.ones(len(rate))
    reverse = np.empty(cause.shape, bool)
    for t, checked in enumerate(audited):
        value = np.ones_like(value) if checked else value * factors[:, t]
        reverse[:, t] = value < 0
    return reverse


def decisions(start, truth, rate, cause):
    previous = phase.decisions(start, truth, rate, cause)
    mapping = [0, 0, 1, 2, 3, 4, 5, 5]
    audit = previous["audit"][:, mapping]
    pick = previous["pick"][:, :, :, mapping, :]
    reverse = previous["reverse"][..., mapping].copy()
    t = np.arange(1, 65)
    age = t - np.maximum.accumulate(t * audit[:, 0])
    for method in (0, 2):
        reverse[..., method] &= age == 1
    reverse[..., 7] = _oracle(rate, cause, audit[:, 7])[:, None]
    if (reverse & audit).any():
        raise AssertionError("An inspected answer was inverted")
    return {"audit": audit, "pick": pick, "reverse": reverse}


def verify(x, z, y):
    start = _binary(z["start"], (24, 512, 2))
    truth = _binary(z["truth"], (24, 512, 64, 2))
    cause = _binary(z["cause"], (24, 64))
    rate = np.asarray(z["rate"])
    np.testing.assert_allclose(
        rate, np.repeat([0.30, 0.35, 0.40], 8), atol=1e-12, rtol=0
    )
    patterns = np.stack(
        [
            initial ^ (np.arange(64) >= switch)
            for switch in (64, 32, 25, 39)
            for initial in (0, 1)
        ]
    )
    np.testing.assert_array_equal(cause, np.tile(patterns, (3, 1)))
    fresh = decisions(start, truth, rate, cause)
    _check({k: z[k] for k in fresh}, fresh)
    metrics = recount(x, truth, fresh["pick"], fresh["reverse"])
    _check({k: y[k] for k in metrics}, metrics)
    return metrics


def report():
    import rtm_repair_memogap_policy as p
    import rtm_repair_memoselective_data as src

    x = p.io.load(src.file(7722, "policy"), p.PINS[7722])
    z = p.io.load(p.file(7731, "policy"), p.PINS[7731])
    y = p.io.load(p.file(7732, "score"), p.PINS[7732])
    return {
        "run": 7733,
        "registration": p.REG,
        "sources": [p.PINS[n] for n in (7722, 7731, 7732)],
        "layout": "Reconstruct eight last-observation policies and gap-aware reversals. Compute the informed parity decision by multiplying signed transition expectations. Recount record, parity and model accuracy.",
    }, verify(x, z, y)


if __name__ == "__main__":
    import rtm_repair_memogap_policy as p

    p.io.save(p.file(7733, "verify"), *report())
