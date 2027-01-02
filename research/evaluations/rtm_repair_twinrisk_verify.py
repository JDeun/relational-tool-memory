"""R7224. Count all calibration histories and reselect controls independently."""

import numpy as np
import rtm_repair_twinrisk_score as score
from rtm_repair_gainpair_verify import DIRECT, compare, pool
from rtm_repair_twinrisk_check import calibrate, states
from rtm_repair_twinrisk_counts import rates

p, io, PINS = score.p, score.io, score.PINS
DEST = p.file(7224, "verify")


def check(f, q, copy):
    mass, estimate = calibrate()
    pairs = [(k, l) for k in range(17) for l in range(17 - k)]
    cal = np.array(
        [
            [0.2, 0.2, estimate[j], 0.08 + 0.84 * (l + 0.5) / (17 - k)]
            for j, (k, l) in enumerate(pairs)
        ]
    )
    state = states(q, estimate, copy)
    compare(f, {"state": state, "mass": mass, "estimate": cal})
    return state, mass, cal


def confirm(index, bank, passed, state, mass, cal):
    rows, wrong = rates(index, bank, state, mass)
    mse = np.stack(
        [
            mass[j] @ ((cal - x) ** 2)
            for j, x in enumerate((0.10, 0.125, 0.20, 0.275, 0.30, 0.35))
        ]
    )
    risk = (wrong[1] + wrong[3]) / 2
    error = (mse[1] + mse[3]) / 2
    checks = np.array(
        [
            4 * error[2] - 3 * error[0] <= 4e-12,
            risk[0] - risk[2] >= 0.01 - 1e-12,
            risk[1] - risk[2] >= 0.01 - 1e-12,
            risk[3] >= risk[2] - 1e-12,
        ]
    )
    avg = pool((rows[:, 1] + rows[:, 3]) / 2)
    alt = np.maximum.reduce([avg[:, :, i, 46] for i in (0, 1, 3)])
    direct = np.maximum.reduce([avg[:, :, 2, i] for i in DIRECT])
    delta = np.stack([avg[:, :, 2, 46] - alt, avg[:, :, 2, 46] - direct], -1)
    ok = passed & (delta[0].min(-1) + 1e-12 >= 0.01) & (delta[1:].min((0, 2)) > 1e-12)
    return {
        "mean": rows.mean(0),
        "wrong": wrong,
        "mse": mse,
        "checks": checks,
        "delta": delta,
        "accepted": ok,
        "both": np.asarray(all(checks) and all(ok)),
    }


def report():
    index, bank, passed = score.inputs()
    frozen = io.load(p.DEST, PINS[7222])
    result = io.load(score.DEST, PINS[7223])
    q = io.load(p.trust.DEST, PINS[7207])["q"]
    c = io.load(p.old.cal.DEST, PINS[7159])["estimate"][1]
    state, mass, cal = check(frozen, q, c)
    compare(result, confirm(index, bank, passed, state, mass, cal))
    return {
        "run": 7224,
        "registration": p.REG,
        "sources": [PINS[n] for n in (7159, 7201, 7204, 7206, 7207, 7213, 7222, 7223)],
        "layout": "Independent enumeration of joint calibration events, correction states, pooled and omitted-group counts.",
    }, {
        "matched": np.array([state.size, mass.size, result["mean"].size]),
        "checks": result["checks"],
        "both": result["both"],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
