"""R8136. Direct conditional-likelihood replay, independent of the KL subtraction."""

import numpy as np
import rtm_repair_memooriginbound_policy as p
from rtm_repair_memooriginbound_replay import replay

io, PINS = p.io, p.PINS
DEST = p.file(8136, "verify")


def band(risk):
    avg = risk.sum(axis=1, dtype=np.float64) / risk.shape[1]
    mean = np.hstack((avg, avg.sum(axis=1, keepdims=True) / 2))
    margin = np.sqrt(2 * np.log(360) / risk.shape[1]) / np.e
    return mean, np.stack((mean - margin, mean + margin), 2)


def report():
    a = io.load(p.DEST, PINS[8134])
    b = io.load(p.file(8135, "score"), PINS[8135])
    risk = []
    for i, k in enumerate(p.K):
        rows = a["counts"][i]
        if rows.shape != (p.N, 8, 4) or not (rows.sum(2) == k).all():
            raise ValueError("Unexpected budget")
        beliefs, loss = replay(rows)
        np.testing.assert_allclose(a["belief"][i], beliefs, atol=1e-12, rtol=0)
        risk.append(loss)
    risk = np.stack(risk)
    estimate, bounds = band(risk)
    for key, x in {"weighted": risk, "estimate": estimate, "band": bounds}.items():
        np.testing.assert_allclose(b[key], x, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(b["lowerExceeds"], bounds[:, 2, 0] > 0.01)
    np.testing.assert_array_equal(b["bothPass"], bounds[:, :2, 1].max(1) <= 0.01)
    return {
        "run": 8136,
        "registration": p.REG,
        "sources": [PINS[8134], PINS[8135]],
        "layout": "Direct conditional log-likelihood integration from the calibration counts; familywise intervals for each history length and condition.",
    }, {"estimate": estimate, "band": bounds}


if __name__ == "__main__":
    io.save(DEST, *report())
