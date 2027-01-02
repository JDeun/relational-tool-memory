"""R7161. Independent rational calibration audit and a non-identifiability witness."""

from fractions import Fraction as F

import numpy as np
import rtm_repair_causecal_score as score
from rtm_repair_causecal_check import joint, reference

p = score.p
io, PINS = p.io, p.PINS
DEST = p.file(7161, "verify")


def witness():
    first = joint([F(7, 10), F(1, 10), F(1, 10), F(1, 10)], F(1, 4))
    second = joint([F(157, 250), F(7, 250), F(43, 250), F(43, 250)], F(1))
    if first != second:
        raise ValueError("Unequal observable laws")
    return np.array([[x.numerator, x.denominator] for x in first])


def compare(frozen, out):
    expected = reference()
    errors = []
    for k, arr in expected.items():
        actual = frozen[k] if k in ("posterior", "estimate") else out[k]
        if actual.shape != arr.shape or not np.allclose(
            actual, arr, atol=1e-12, rtol=0
        ):
            raise ValueError(f"Different {k}")
        errors.append(np.max(abs(actual - arr)))
    if not np.array_equal(frozen["mode"], expected["posterior"].argmax(-1)):
        raise ValueError("Inconsistent MAP")
    m = expected["mse"][:, 0]
    ok = [x.sum() <= 0.575 and max(x[0], x[4]) < 0.25 for x in m]
    ok.append(m[0].sum() - m[1].sum() >= 0.05)
    if not np.array_equal(ok, out["accepted"]):
        raise ValueError("Different calibration gate")
    return np.array(errors), np.array(ok)


def report():
    from rtm_repair_farbank_tools import execute

    data = io.load(p.first.DEST, PINS[7132])
    frozen = io.load(p.DEST, PINS[7159])
    result = io.load(score.DEST, PINS[7160])
    for k, v, b in np.ndindex(16, 2, 2):
        x = data["historyExample"][4 * k + v, 0]
        if execute(k // 2, b, x) != frozen["rawReply"][k, v, b]:
            raise ValueError("Changed reference reply")
    signs = np.array([(1, 1), (-1, -1), (-1, 1), (1, -1)])
    predicted = signs[:, :, None, None] * np.array([1, -1])[None, None, :, None]
    if not np.array_equal(frozen["matches"], np.broadcast_to(predicted, (4, 2, 2, 16))):
        raise ValueError("Changed signs")
    errors, ok = compare(frozen, result)
    return {
        "run": 7161,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7132, 7159, 7160)],
        "layout": "Maximum count, posterior, estimation and loss errors against exact fractions. Witness gives numerator and denominator of each identical pair of match probabilities in ++ -- -+ +- order. Priors 70/10/10/10 percent at c=1/4 and 62.8/2.8/17.2/17.2 percent at c=1.",
    }, {"errors": errors, "accepted": ok, "witness": witness()}


if __name__ == "__main__":
    io.save(DEST, *report())
