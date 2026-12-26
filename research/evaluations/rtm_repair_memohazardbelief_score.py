"""R7769. Integrate only the policies whose decisions are invariant to risk magnitude."""

import numpy as np
import rtm_repair_memohazardbelief_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "f57eb9ce0d3ec1a1a71dd068c79c6e1bf79b6433100bd4f34f2fbbf187de53ca"
COMMIT = "60dc5b691e642cc41ea8042d8870555107d2a466"
DEST = p.file(7769, "score")


def evaluate(y, z):
    mix = z["mix"]
    data = y["riskgroups"]
    if (
        mix.shape != (4, 5, 3, 96, 3)
        or data.shape != (2, 5, 2, 16, 3, 5)
        or not all(np.isfinite(x).all() for x in (mix, data))
        or mix.min() < 0
    ):
        raise ValueError("Invalid probability law")
    np.testing.assert_allclose(mix.sum(-1), 1, rtol=0, atol=1e-12)
    np.testing.assert_array_equal(z["low"], p.LOW)
    np.testing.assert_array_equal(z["hazard"], p.HAZARD)
    np.testing.assert_allclose(data[0, ..., 1], data[1, ..., 1], atol=1e-12, rtol=0)
    # At equal risks the risk-only strategy randomizes, which yields the
    # exact midpoint of the two deterministic risk placements in expectation.
    levels = np.stack([data[0, ..., 2], data[0, ..., 1], data[1, ..., 2]], -1)
    arms = 0.5 * (levels[1:] + levels[:-1])
    fixed = np.broadcast_to([[0.0, 1, 0], [0.5, 0, 0.5], [1.0, 0, 0]], (4, 5, 3, 3))
    policy = np.concatenate([mix.mean(3), fixed], 2)
    groups = np.einsum("rhpa,rmgka->rhmgkp", policy, arms)
    pooled = groups[:, 1:].mean((0, 1))
    diff = pooled[:, :, 0, :1] - pooled[:, :, 0, [1, 3]]
    rivals = pooled[:, :, :1, 0] - pooled[:, :, 1:, 0]
    gain = diff.mean(1)
    gap = rivals.mean(1)
    fixed_gap = (groups[:, 0, :, :, 0, 0] - groups[:, 0, :, :, 0, 1]).mean((0, 2))
    a, b = adjusted(diff), adjusted(rivals)
    keep = (a <= 0.05).all(1) & (gain >= 0.005).all(1) & (fixed_gap >= -0.005)
    superior = (b <= 0.05).all(1) & (gap >= 0.01).all(1)
    return {
        "groups": groups,
        "pooled": pooled,
        "gain": gain,
        "gap": gap,
        "fixedGap": fixed_gap,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
        "action": policy,
    }


def report():
    if LOCK != PINS[7768]:
        raise ValueError("Wrong state distribution")
    return {
        "run": 7769,
        "registration": p.REG,
        "sources": [PINS[7760], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Four risk pairs, five hazards, two models, sixteen families, three readers, six policies (Bayes, clipped, cumulative, margin, reported high, true high). Primary average excludes the stationary condition.",
    }, evaluate(io.load(p.src.file(7760, "score"), PINS[7760]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
