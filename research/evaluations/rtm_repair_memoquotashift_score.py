"""R8069. Sensitivity of locked decisions to changes in evidence reliability."""

import numpy as np
import rtm_repair_memoquotashift_policy as p

io, PINS = p.io, p.PINS
LOCK = "2eb7721ae900b10e637e82c5e47764831453ebad143444384e0d592c4a9be076"
COMMIT = "36eb212bcef5497466875a6315eafc9823c64d61"
DEST = p.file(8069, "score")


def evaluate(x):
    correct = (x["actions"] == x["target"][None, :, None, :]).all(-1)
    score = np.einsum("ri,mia->rma", x["weight"], correct)
    slope = score[-1] - score[0]
    coeff = np.stack((score[0], slope), axis=-1)
    np.testing.assert_allclose(
        score, score[0] + x["rate"][:, None, None] * slope, rtol=0, atol=1e-12
    )
    delta = score[:, :, 0] - score[:, :, 1]
    return {
        "accuracy": score,
        "coeff": coeff,
        "delta": delta,
        "pass": (delta[7] >= 0.05) & (delta[1] >= -0.02),
    }


def report():
    if LOCK != PINS[8068]:
        raise ValueError("Changed decisions")
    x = io.load(p.DEST, LOCK)
    return {
        "run": 8069,
        "registration": p.REG,
        "sources": [LOCK],
        "commit": COMMIT,
        "freeze": LOCK,
        "arms": p.ARMS,
        "layout": "Exact-action accuracy by r, model and arm. Coefficients are intercept then slope. Delta is slot less noPast.",
    }, evaluate(x)


if __name__ == "__main__":
    io.save(DEST, *report())
