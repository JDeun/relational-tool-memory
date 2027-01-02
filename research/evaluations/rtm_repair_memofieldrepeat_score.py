"""R7817. Does counting independent incidents improve which reports to trust?"""

import numpy as np
import rtm_repair_memofieldrepeat_policy as p
from rtm_repair_memofieldaudit_score import one
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "f8b33c3fbca7c5d70e69a44a2c115256cc92e1788e6452c020a8a1ff514dd785"
COMMIT = "fa5cac1eed367ae1f6756482ecc88a865103ed82"
DEST = p.file(7817, "score")


def evaluate(data, z):
    acceptance = z["accept"]
    if (
        acceptance.shape != (2, 64, 2, 2, 3, 2, 5, 8)
        or not ((acceptance >= 0) & (acceptance <= 1)).all()
    ):
        raise ValueError("Invalid adoption rates")
    np.testing.assert_array_equal(z["quality"], p.QUALITY)
    np.testing.assert_array_equal(z["drift"], p.DRIFT)
    g = np.stack(
        [
            np.stack(
                [
                    one(data, rate, q / 20, acceptance[..., i, j, :])
                    for j, q in enumerate(p.QUALITY)
                ],
                2,
            )
            for i, rate in enumerate(p.DRIFT)
        ],
        2,
    )
    np.testing.assert_array_equal(g[..., 2, 4], 1)
    np.testing.assert_allclose(g[..., 0, :], g[..., 3, :], rtol=0, atol=1e-14)
    overall = g.mean(1)
    avg = g.mean((2, 3))
    d = avg[:, :, 0, 0] - avg[:, :, 0, 1]
    gain = d.mean(1)
    a = adjusted(d[..., [0, 2]])
    keep = (
        (a <= 0.05).all(1)
        & (gain[:, 0] >= 0.005)
        & (gain[:, 2] >= 0.0025)
        & (gain[:, 3] >= -0.005)
    )
    return {
        "groups": g,
        "overall": overall,
        "summary": overall.mean((1, 2)),
        "gain": gain,
        "adjusted": a,
        "keep": keep,
    }


def report():
    if LOCK != PINS[7816]:
        raise ValueError("Changed gates")
    return {
        "run": 7817,
        "registration": p.REG,
        "sources": [PINS[7810], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, drift, reliability, selector, policy, metric (version, both versions, output, both outputs, acceptance). Ten equal conditions. Test deduplication vs counting copies.",
    }, evaluate(io.load(p.prior.DEST, PINS[7810]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
