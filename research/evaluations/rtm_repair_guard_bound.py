"""R6653. Recompute shared activation ceilings after changing the learned write."""

import numpy as np
import rtm_repair_guard_residual as audit
import rtm_repair_span_bound as prior

score = audit.score
policy = score.policy
data = score.data
PINS = data.PINS
io = data.io
DEST = data.file(6653, "bound")


def report():
    v = io.load(policy.DEST, PINS[6647])["choice"][:, :, 0]
    ids = io.load(policy.prior.replica.trust.DEST, PINS[6591])["ticket"][
        list(policy.prior.CONDITIONS)
    ]
    edge = io.load(score.old.old.DEST, PINS[6596])["edge"][
        list(policy.prior.CONDITIONS)
    ]
    saved = io.load(score.DEST, PINS[6648])
    out = np.empty((2, 2, 39, 4, 2, 2))
    for m, s, c, g in np.ndindex(2, 2, 4, 2):
        cell = v[m, s, :, c, g]
        result, by = prior.cap(
            np.concatenate((cell[policy.MAIN : policy.MAIN + 1], cell)),
            ids[c, g],
            edge[c, g],
        )
        out[m, s, :, c, g] = result[1:]
        rates = saved["rate"][m, s, 1, :, c, g]
        np.testing.assert_allclose(
            by[1:].sum(-1), rates[policy.MAIN] - rates, rtol=0, atol=1e-12
        )
    limit = np.stack(
        [np.take(out, h, axis=2).min(2) for h in (policy.DIRECT, policy.FIXED)], -2
    )
    if (saved["lead"][..., 1:] > limit[:, :, None, ..., 0] + 1.0e-12).any():
        raise ArithmeticError("Beyond ceiling")
    excluded = (limit[:, :, :2] < 0.01 - 1.0e-12).sum((0, 1, 2, 3))
    return {
        "run": 6653,
        "registration": audit.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[n] for n in (6591, 6596, 6647, 6648)],
        "layout": "Cell bounds against direct and fixed readers, with per-ticket and per-event oracles. Exclusion counts out of 16 mandatory cells.",
    }, {"limit": limit, "perReader": out, "excluded": excluded}


if __name__ == "__main__":
    io.save(DEST, *report())
