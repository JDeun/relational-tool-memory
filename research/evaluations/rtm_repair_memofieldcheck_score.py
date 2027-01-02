"""R7811. Integrate changes after the two semantic choices have been frozen."""

import numpy as np
import rtm_repair_memofieldcheck_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS = p.io, p.PINS
LOCK = "8a24fb5edf9d3f49496de338e89d1a8b7ecec652d0b31fa4b7082f2a61abf5b0"
COMMIT = "fa5cac1eed367ae1f6756482ecc88a865103ed82"
DEST = p.file(7811, "score")


def effects(x, rate):
    v = x["vote"]
    out = x["output"]
    if (
        v.shape != (2, 64, 2, 2, 3)
        or out.shape != (64, 2)
        or not np.isin(v, [-1, 0, 1]).all()
        or not np.isin(out, [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid semantic or output choices")
    truth = (1 - 2 * rate) * np.array([1.0, -1.0])[:, None]
    # The predicted answer sign is a constant plus a coefficient times
    # the selected history sign. Retain both even for equal predictions.
    intercept = out.mean(1)[None, :, None, None, None]
    slope = ((out[:, 0] - out[:, 1]) / 2)[None, :, None, None, None]

    def reward(correlation):
        return np.stack(
            [
                0.5 + 0.5 * correlation,
                0.5 + 0.5 * (truth * intercept + correlation * slope),
            ],
            -1,
        )

    return reward(v * truth), reward(np.ones_like(v, dtype=float))


def pair(l, r):
    return np.stack([(l + r) / 2, l * r], -1).reshape(
        (*np.broadcast_shapes(l.shape, r.shape)[:-1], 4)
    )


def outcomes(original, updated):
    def combine(a, b):
        return pair(a[:, :, :, :, None], b[:, p.NEXT, :, None])

    return (
        combine(original, original),
        combine(updated, original),
        combine(original, updated),
        combine(updated, updated),
    )


def table(x, rate):
    a, l, r, b = outcomes(*effects(x, rate))
    if (
        x["order"].shape != (2, 64, 2, 2, 2, 3)
        or not np.isin(x["order"], [-1, 0, 1]).all()
    ):
        raise ValueError("Invalid routing priority")
    q = 0.5 * (1 + x["order"][..., None])
    y = np.stack([a, 0.5 * (l + r), q * l + (1 - q) * r, (1 - q) * l + q * r, b], -2)
    return y.reshape(2, 16, 4, 2, 2, 2, 3, 5, 4).mean((2, 3, 4, 5))


def assess(main, control, others):
    diff = main - control
    direct = main[:, :, None, :] - others
    gain = diff.mean(1)
    a = adjusted(diff[..., [0, 2]])
    b = adjusted(direct[..., [0, 2]].reshape(2, 16, 4)).reshape(2, 2, 2)
    keep = (
        (a <= 0.05).all(1)
        & (gain[:, 0] >= 0.01)
        & (gain[:, 2] >= 0.005)
        & (gain[:, 3] >= -0.005)
    )
    superior = (
        keep
        & (b <= 0.05).all((1, 2))
        & (direct[..., [0, 2]].mean(1) >= 0.01).all((1, 2))
    )
    return {
        "gain": gain,
        "adjusted": a,
        "againstDirect": b,
        "keep": keep,
        "superior": superior,
    }


def evaluate(x):
    g = np.stack([table(x, rate) for rate in (0, 0.25, 0.5)], 2)
    np.testing.assert_array_equal(g[:, :, 2, :, 1:4, 0], 0.75)
    np.testing.assert_array_equal(g[:, :, :, :, 4, :2], 1)
    np.testing.assert_array_equal(
        g[:, :, :, :, 1], 0.5 * (g[:, :, :, :, 2] + g[:, :, :, :, 3])
    )
    return dict(
        groups=g,
        overall=g.mean(1),
        routing=((1 + x["vote"] * np.array([1, -1])[:, None]) / 2).mean((1, 2, 3)),
        **assess(g[:, :, 1, 0, 2], g[:, :, 1, 0, 1], g[:, :, 1, 1:, 2]),
    )


def report():
    if LOCK != PINS[7810]:
        raise ValueError("Changed decisions")
    return {
        "run": 7811,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, drift (0, .25, .50), selector, policy (none, random, low, high, both), metric (version, both versions, individual output, both outputs). Exact independent probabilities.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
