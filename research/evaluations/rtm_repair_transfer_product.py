"""R6392. Score frozen separated readers and check the independence identity."""

import numpy as np
import rtm_repair_transfer_score as score
import rtm_repair_transfer_separate as separate

io = score.io
PINS = score.PINS
DEST = score.channel.file(6392, "product")
FREEZE = "50f4cbd969e1964e91ee53e2ed96da45e9950253"


def score_policy(c, z, b, v, w, reader):
    cell, pick = score.joint_mass(c, z, b, w)
    index = v["index"][0]
    coef = (cell[:, 0] - cell[:, 1]).reshape(3, -1)
    weights = pick.reshape(6, -1)
    flat = reader[..., index.ravel()]
    out = np.einsum("msan,kn,hn->msahk", flat, coef, weights, optimize=True)
    result = 0.61375 + 0.21375 * out * (3 / w.sum())
    return np.concatenate([result.mean(-1, keepdims=True), result], axis=-1)


def report():
    c, z, b, v, _, _ = score.inputs()
    raw = io.load(score.DEST, PINS[6388])
    alt = io.load(separate.DEST, PINS[6391])
    sign = 1 - 2 * raw["topic"]
    reader = (alt["choice"] * sign[:, None]).mean(-2)
    text = (np.sign(alt["text"]) * sign).mean(-1)
    direction = np.sign(v["part"].sum(-1))
    np.testing.assert_allclose(reader, text[..., None] * direction, atol=1e-14, rtol=0)
    both = np.concatenate(
        [reader, np.broadcast_to(direction, (2, 2, 1, len(direction)))], axis=2
    )
    rates = np.stack(
        [
            score_policy(c, z, b, v, score.shift.masses(c, z, e, r), both)
            for e, r in score.GRID
        ],
        axis=3,
    )
    oracle = rates[0, 0, -1]
    rates = rates[:, :, :-1]
    factored = 0.61375 + text[..., None, None, None] * (oracle - 0.61375)
    np.testing.assert_allclose(rates, factored, atol=1e-12, rtol=0)
    diff = rates[:, :, :, :, -1] - raw["rate"][:, :, 0:1, :, -1]
    checks = np.stack(
        [
            diff[:, :, :, 0, 0] >= 0.005 - 1e-12,
            diff[:, :, :, 1:, 0].mean(-1) >= 0.005 - 1e-12,
            diff[..., 1:].min((-1, -2)) >= -0.01 - 1e-12,
        ],
        -1,
    )
    return {
        "run": 6392,
        "registration": separate.REG,
        "freeze": FREEZE,
        "readers": separate.NAMES,
        "sources": [PINS[k] for k in (6376, 6378, 6380, 6383, 6388, 6391)],
        "layout": "Text accuracy, both outputs correct, hypothetical perfect text using the same fixed direction estimator. Deltas against joint internal with weighted intervention. Checks by model, seed, reader, requirement.",
    }, {
        "text": (1 + text) / 2,
        "rate": rates,
        "perfectText": oracle,
        "delta": diff,
        "checks": checks,
    }


if __name__ == "__main__":
    io.save(DEST, *report())
