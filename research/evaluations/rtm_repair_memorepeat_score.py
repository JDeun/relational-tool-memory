"""R7531. Expected value of repeating one input with exact integer weights."""

import numpy as np
import rtm_repair_memorepeat_policy as p
from rtm_repair_memobind_score import holm

io, PINS = p.io, p.PINS
DEST = p.file(7531, "score")
LOCK = "c9c4a67b2cac9edea38e963d3445e1301fdb5097e05bbeebb0481f6d9f9b2cee"
COMMIT = "c4cf7cd38dfe74c3b8b70ef1f95ef3310867e6ee"
# Two worlds, two twentieth-based error rates, two half-weights for
# selection and credit, twenty units of reliability for the replacement.
DEN = 2 * 20 * 20 * 2 * 2 * 20


def scaled(v, pick, error):
    a, b = np.rint(error * 20).astype(int)
    if not np.allclose([a, b], error * 20, atol=1e-14, rtol=0):
        raise ValueError("Invalid rates")
    score = np.zeros((3, 3, 32, 8, 7), np.int64)
    for w, i, j in np.ndindex(2, 2, 2):
        weight = (a if i != w else 20 - a) * (b if j != w else 20 - b)
        left = (2 * pick[..., i, j, :]).astype(np.int64)

        def credit(k, l, w=w):
            return 1 + (1 - 2 * w) * v[..., k, l, 0].astype(np.int64)

        old = credit(i, j)

        def modes(clean, wrong, old=old):
            noisy = 9 * clean + wrong
            return np.stack([20 * clean, 2 * noisy, 10 * old + noisy], axis=1)

        past = modes(credit(w, j), credit(1 - w, j))
        check = modes(credit(i, w), credit(i, 1 - w))
        score[..., :6] += weight * (
            past[..., None] * left[:, None] + check[..., None] * (2 - left[:, None])
        )
        score[..., 6] += weight * 40 * old[:, None]
    if score.min() < 0 or score.max() > DEN:
        raise ValueError("Probability out of range")
    return score


def paired(delta):
    if delta.shape != (2, 16) or delta.dtype.kind != "i":
        raise ValueError("Expected 16 paired styles")
    sums = np.zeros((1, 2), np.int64)
    for d in delta.T:
        sums = np.vstack([sums + d, sums - d])
    return (abs(sums) >= abs(delta.sum(1))).mean(0)


def evaluate(z):
    v, pick = z["votes"], z["pick"]
    if (
        v.shape != (3, 32, 8, 2, 2, 3)
        or v.dtype.kind != "i"
        or not np.isin(v, (-1, 0, 1)).all()
        or pick.shape != (3, 32, 8, 2, 2, 6)
        or not np.isin(pick, (0, 0.5, 1)).all()
        or not np.array_equal(pick, p.choices(z["strength"]))
        or not np.array_equal(z["rates"], p.RATES)
        or not np.array_equal(z["methods"], p.METHODS)
    ):
        raise ValueError("Invalid actions")
    scores = np.stack([scaled(v, pick, e) for e in p.RATES], axis=2)
    if not np.array_equal(2 * scores[..., 1], scores[..., 2] + scores[..., 3]):
        raise ValueError("Mixture mismatch")
    expected = scores.mean((3, 4)) / DEN
    mean = expected.mean(2)
    d = mean[..., :1] - mean[..., 1:]
    valid = (
        (d[:, 0, 0] >= 0.01 - 1e-12)
        & (d[:, 0, [1, 2, 4]] > 1e-12).all(1)
        & (d[:, 1:, 0] >= -1e-12).all(1)
    )
    main = scores[:, 0, :, :, :, 0].sum(1)
    bylang = main.reshape(3, 32, 2, 4).mean((1, 3)) / (5 * DEN)
    style = main.reshape(3, 2, 16, 8).sum((1, 3))
    raw = paired(style[:2] - style[2])
    adj = holm(raw)
    passed = (
        (adj <= 0.05)
        & (bylang[:2] > bylang[2]).all(1)
        & (mean[:2, 0, 0] - mean[2, 0, 0] >= 0.02 - 1e-12)
    )
    return {
        "expected": expected,
        "means": mean,
        "valid": valid,
        "perLanguage": bylang,
        "styles": style,
        "p": raw,
        "adjusted": adj,
        "passed": passed,
    }


def report():
    if LOCK != PINS[7530]:
        raise ValueError("Changed decisions")
    return {
        "run": 7531,
        "registration": p.REG,
        "sources": [LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Readers Qwen, Gemma, cosine. Repeat correct, 10% noise, half copy plus half noisy. Five error pairs. Six selectors then no repeat. Per-language and paired-style results for accurate replacement.",
    }, evaluate(io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
