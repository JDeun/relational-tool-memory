"""R7696. Expected restored records versus correct XOR under paired checks."""

import numpy as np
import rtm_repair_memoboundary_policy as p
from rtm_repair_memodisplay_score import target

io, PINS = p.io, p.PINS
LOCK = "5adc90888d5ac66b0eed6bb5ae481c288a8ecd0559e2da191df95a1edf281df2"
COMMIT = "0dd7a058085cbc432fde2de034c5b821ceae81c5"
DEST = p.file(7696, "score")


def behavior(z):
    audit = z["audit"]
    corr = (1 - 2 * z["h"][:, None, None]) ** z["since"]
    success = 0.5 * (1 + corr * z["direction"])
    # Joint audit verifies both, then on the second point the parity is
    # known but the unobserved pair is either correct or fully inverted.
    restore = np.where(audit, 0.75, (success + 1) / 2)
    parity = np.where(audit, 1.0, restore)
    np.testing.assert_allclose(restore[..., 3:5], 0.75, rtol=0, atol=1.0e-12)
    np.testing.assert_allclose(parity[..., 4], 1.0, rtol=0, atol=1.0e-12)
    total = restore.mean(1)
    if (total > total[:, 6:] + 1.0e-12).any():
        raise ValueError("Above optimal audit allocation")
    return restore, parity


def evaluate(x, z):
    restore, parity = behavior(z)
    v = x["vote"]
    if v.shape != (2, 4, 1024, 20) or not np.isin(v, (-1, 0, 1)).all():
        raise ValueError("Invalid responses")
    mass = parity.mean(1)
    score = []
    for e in range(4):
        score.append(
            ((1 + v[:, np.arange(4) ^ e] * target()[None, :, :, None]) / 2).mean((1, 2))
        )
    # Because the initial pair is uniform, the two single-error scores agree,
    # as do scores with either zero or two wrong records.
    np.testing.assert_array_equal(score[1], score[2])
    np.testing.assert_array_equal(score[0], score[3])
    response = mass[..., None, None] * score[0] + (1 - mass[..., None, None]) * score[1]
    total = restore.mean(1)
    average = total.mean(0)
    gain = (response[:, 0] - response[:, 3]).mean(0)
    passed = (
        average[0] - average[3] >= 0.03 - 1.0e-12
        and average[0] - average[1] >= 0.01 - 1.0e-12
        and total[:, 0].min() >= 0.75 - 1.0e-12
        and (gain[:, 0] >= 0.005 - 1.0e-12).all()
    )
    return {
        "restore": restore,
        "parity": parity,
        "total": total,
        "average": average,
        "response": response,
        "gain": gain,
        "shortfall": total[:, 6:] - total,
        "double": (parity - restore).mean(1),
        "passed": np.array(passed),
    }


def report():
    if PINS[7695] != LOCK:
        raise ValueError("Policy modified")
    return {
        "run": 7696,
        "registration": p.REG,
        "sources": [PINS[7689], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Hazard, pair, method. Shortfall is optimal expected restoration minus each policy. Double is the fraction of simultaneous errors. Response averages all times using the fixed R7689 choices.",
    }, evaluate(io.load(p.src.file(7689, "policy"), PINS[7689]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
