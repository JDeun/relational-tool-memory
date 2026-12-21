"""R6427. Cross-check the paired regret through four possible action outcomes."""

import numpy as np
import rtm_repair_reweight_rank as rank

opposite = rank.opposite
score = rank.score
PINS = rank.PINS
io = rank.io
DEST = score.data.file(6427, "proof")


def outcomes(decisions, pairs, mass):
    first, second = [
        (1 + decisions[..., pairs[:, i], :].astype(float)) / 2 for i in range(2)
    ]
    same = first * second + (1 - first) * (1 - second)
    straight = first * (1 - second)
    reverse = (1 - first) * second
    np.testing.assert_allclose(straight + reverse + same, 1, rtol=0, atol=1e-14)
    good = (mass[0] + mass[1]) / 2
    bad = (mass[0] - mass[1]) / 2
    result = 0.4 + 0.4275 * (straight @ good + reverse @ bad + (same @ mass[0]) / 2)
    plus = (mass[2] + mass[1]) / 2
    minus = (mass[2] - mass[1]) / 2
    wrong = 0.4275 * (straight @ minus + reverse @ plus)
    return result, wrong


def report():
    a = io.load(opposite.DEST, PINS[6425])
    y = io.load(score.DEST, PINS[6419])
    p = io.load(score.policy.DEST, PINS[6418])
    ref = io.load(score.direct.DEST, PINS[6410])
    value, wrong = outcomes(p["choice"], y["pairs"], a["mass"])
    limit = 0.4 + 0.4275 * ref["direction"][1].mean()
    error = np.array(
        [
            abs(value - a["rate"]).max(),
            abs(wrong - a["wrong"]).max(),
            abs(limit - a["upper"]),
            abs(limit - value - wrong - a["lost"]).max(),
        ]
    )
    np.testing.assert_allclose(error, 0, atol=1e-12, rtol=0)
    return {
        "run": 6427,
        "registration": opposite.REG,
        "sources": [PINS[n] for n in (6410, 6418, 6419, 6425)],
        "layout": "Residuals for independent four-event reward, opposite-action cost, perfect-text bound and same-action cost.",
    }, {"error": error}


if __name__ == "__main__":
    io.save(DEST, *report())
