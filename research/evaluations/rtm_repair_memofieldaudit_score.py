"""R7814. Compare reliability histories on exactly one fresh observation."""

import numpy as np
import rtm_repair_memofieldaudit_policy as p
import rtm_repair_memofieldcheck_score as base

io, PINS = p.io, p.PINS
LOCK = "90fd10967b9c7f8c28acc7b8d4afcebeddfafc5b3c3c908e511a0ff0ce41c4a7"
COMMIT = "fa5cac1eed367ae1f6756482ecc88a865103ed82"
DEST = p.file(7814, "score")


def one(data, rate, reliability, accept):
    old, correct = base.effects(data, rate)
    # If the observed reply is wrong it picks the opposite stored history.
    # The constant output sign does not change, only its variable part flips.
    noisy = correct.copy()
    noisy[..., 0] = reliability
    out = data["output"]
    slope = (out[:, 0] - out[:, 1]) / 2
    noisy[..., 1] -= (1 - reliability) * slope[None, :, None, None, None]
    accepted = old[..., None, :] + accept[..., None] * (noisy - old)[..., None, :]
    left = (1 + data["order"][..., None]) / 2
    a = base.pair(
        accepted[:, :, :, :, None], old[:, p.prior.NEXT, :, None, :, :, None, :]
    )
    b = base.pair(
        old[:, :, :, :, None, :, None, :], accepted[:, p.prior.NEXT, :, None, :]
    )
    y = left[..., None] * a + (1 - left[..., None]) * b
    adopted = (
        left * accept[:, :, :, :, None] + (1 - left) * accept[:, p.prior.NEXT, :, None]
    )
    return (
        np.concatenate([y, adopted[..., None]], -1)
        .reshape(2, 16, 4, 2, 2, 2, 3, 8, 5)
        .mean((2, 3, 4, 5))
    )


def evaluate(data, z):
    accept = z["accept"]
    if (
        accept.shape != (2, 64, 2, 2, 3, 2, 5, 8)
        or not ((accept >= 0) & (accept <= 1)).all()
    ):
        raise ValueError("Invalid adoption rates")
    np.testing.assert_array_equal(z["quality"], p.QUALITY)
    np.testing.assert_array_equal(z["drift"], p.DRIFT)
    g = np.stack(
        [
            np.stack(
                [
                    one(data, rate, q / 20, accept[..., i, j, :])
                    for j, q in enumerate(p.QUALITY)
                ],
                2,
            )
            for i, rate in enumerate(p.DRIFT)
        ],
        2,
    )
    np.testing.assert_array_equal(g[:, :, :, :, :, 1, 4], 1)
    np.testing.assert_array_equal(g[:, :, :, :, :, 2, 4], 0)
    np.testing.assert_array_equal(g[:, :, 1, 2:, :, 3], g[:, :, 1, 2:, :, 1])
    overall = g.mean(1)
    avg = g.mean((2, 3))
    first = base.assess(avg[:, :, 0, 0], avg[:, :, 0, 1], avg[:, :, 1:, 0])
    oracle = base.assess(avg[:, :, 0, 3], avg[:, :, 0, 1], avg[:, :, 1:, 3])
    return dict(
        groups=g,
        overall=overall,
        summary=overall.mean((1, 2)),
        **first,
        knownGain=oracle["gain"],
        knownAdjusted=oracle["adjusted"],
        knownKeep=oracle["keep"],
    )


def report():
    if LOCK != PINS[7813]:
        raise ValueError("Changed gates")
    return {
        "run": 7814,
        "registration": p.REG,
        "sources": [PINS[7810], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, drift, reliability, selector, policy, metric (version, both versions, individual output, both outputs, acceptance). Equal weight across ten environments. Separate Holm families for 12 audits and known rates.",
    }, evaluate(io.load(p.prior.DEST, PINS[7810]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
