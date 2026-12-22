"""R7630. Integrate historical evidence, verification and changes in joint error rates."""

import numpy as np
import rtm_repair_memodepend_policy as p

io, PINS = p.io, p.PINS
LOCK = "28506d8c13423d5acad54e683aa78411ce81c11cd7183131fafffb94bbcf908f"
COMMIT = "bc1f93340e43d2b21acfc97a87c4f966b98dc059"
DEST = p.file(7630, "score")
# Unit for second-check chances includes factor 3 for checks on agreement.
UNIT = 12 * 2 * 80**4


def odds(z):
    np.testing.assert_array_equal(z["preferMismatch"], p.decide(z["occurrences"]))
    np.testing.assert_array_equal(z["mass"], p.MASS)
    weighted = z["historyMass"] @ z["preferMismatch"]
    out = np.zeros((3, 3, 8, 2), np.int64)
    for past, now in np.ndindex(3, 3):
        a = int(weighted[past]) * 12
        b = (UNIT, 0, UNIT // 2)[now]
        out[past, now] = [
            ((UNIT - a) // 3, a),
            (0, 0),
            (0, 0),
            (UNIT, UNIT),
            (UNIT // 4, UNIT // 4),
            (0, UNIT),
            (UNIT // 3, 0),
            ((UNIT - b) // 3, b),
        ]
    return out


def transitions(z):
    chance = odds(z)
    # Last axes are residual left and right error flags packed as a number.
    mass = np.zeros((3, 3, 8, 4), np.int64)
    calls = np.zeros((3, 3, 8), np.int64)
    for error, side in np.ndindex(4, 2):
        flag = 2 >> side
        after = error & ~flag
        repeat = chance[..., int(bool(error & flag))]
        freq = z["mass"][None, :, error, None]
        both = repeat * freq
        one = (UNIT - repeat) * freq
        mass[:, :, 1, error] += one[:, :, 1]
        one[:, :, 1] = 0
        mass[:, :, :, after] += one
        mass[..., 0] += both
        calls += one + 2 * both
    total = UNIT * 80 * 2
    if (
        not (mass.sum(-1) == total).all()
        or not (4 * calls[:, :, [0, 4, 5, 6, 7]] == 5 * total).all()
    ):
        raise ArithmeticError("Unbalanced intervention or observation budget")
    return mass / total, calls / total


def evaluate(x, z):
    mass, calls = transitions(z)
    target = np.array(
        [
            1 - 2 * (a ^ b ^ l ^ r)
            for _, l, r in np.ndindex(2, 2, 2)
            for a, b in np.ndindex(2, 2)
        ]
    ).reshape(8, 4)
    vote = x["vote"]
    if vote.shape != (2, 32, 8, 4, 14) or not np.isin(vote, (-1, 0, 1)).all():
        raise ValueError("Invalid captures")
    # The replacement state uses the response from the verified side and
    # the other original record unless a second check has been made.
    by_error = []
    for e in range(4):
        read = vote[:, :, :, np.arange(4) ^ e, :]
        by_error.append(
            ((1 + read * target[None, None, :, :, None]) / 2).mean((1, 2, 3))
        )
    response = np.einsum("abse,emk->absmk", mass, np.stack(by_error))
    restore = mass[..., 0]
    parity = restore + mass[..., 3]
    np.testing.assert_allclose(
        response[:, :, 3],
        np.broadcast_to(by_error[0], response[:, :, 3].shape),
        rtol=0,
        atol=1.0e-12,
    )
    np.testing.assert_allclose(restore[:, 2, 0], restore[:, 2, 4], rtol=0, atol=1.0e-12)
    same = np.arange(3)
    gain = (restore[same, same, 0] - restore[same, same, 4]).mean()
    diff = (response[same, same, 0] - response[same, same, 4]).mean(0)
    passed = (
        gain >= 0.01 - 1.0e-12
        and (diff[:, 0] >= 0.005 - 1.0e-12).all()
        and (diff[:, 12] >= -0.005 - 1.0e-12).all()
    )
    return {
        "restore": restore,
        "parity": parity,
        "calls": calls,
        "response": response,
        "errors": mass,
        "historyPreference": odds(z)[:, 0, 0, 1] / UNIT,
        "ledgerGain": np.array(gain),
        "gain": diff,
        "passed": np.array(passed),
    }


def report():
    if LOCK != PINS[7629]:
        raise ValueError("Unexpected decision rule")
    return {
        "run": 7630,
        "registration": p.REG,
        "sources": [PINS[7626], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "History, current environment, verification policy, then backbone and method for response scores. Gain averages equal environments relative to matched random checks.",
    }, evaluate(io.load(p.base.DEST, PINS[7626]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
