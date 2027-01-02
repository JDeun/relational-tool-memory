"""R6252. Separate recovery purchases from repair errors across all block phases."""

import numpy as np
import rtm_repair_phase_path as path

timing = path.timing
io = timing.io
PINS = timing.PINS
DEST = timing.train.data.file(6252, "phase-detail")


def rates(y, pre, name, t):
    if name == "fixed":
        return np.full((8, 64, 3), 0.25)
    return y[pre + "_" + name + "_purchase"][t]


def measure(avg, rate):
    out = {"avg": avg, "rate": rate, "error": avg - 0.04 * rate[..., None, None, None]}
    for key, idx in (("four", [1, 0, 2, 3]), ("twelve", [0, 1, 2, 3])):
        panel = timing.scores(avg[:, :, idx])
        for label in (
            "saving",
            "advantage",
            "strong",
            "criteria",
            "passed",
            "distinct",
        ):
            out[key + "_" + label] = panel[label]
        diff = avg[:, :, idx[0], 4, ..., 0] - avg[:, :, 3, 4, ..., 0]
        out[key + "_protected"] = panel["passed"] & (diff <= 0.01 + 1e-12)
    return out


def report():
    design = io.load(path.design.DEST, PINS[6250])
    y = io.load(path.DEST, PINS[6251])
    avg = np.empty((16, 2, 4, 6, 2, 2, 11))
    rate = np.empty(avg.shape[:4])
    for t, (lo, hi) in enumerate(design["windows"]):
        for h, pre in enumerate(timing.train.data.COHORTS):
            for j, name in enumerate(timing.METHODS):
                inspections = rates(y, pre, name, t)
                timing.close(inspections.reshape(8, 16, 4, 3).sum(2), 1)
                rate[t, h, j] = timing.summary(inspections, lo, hi)
                avg[t, h, j] = timing.summary(y[pre + "_" + name + "_cost"][t], lo, hi)
    timing.close(rate[:, :, :, :2], 0.25)
    return {
        "run": 6252,
        "registration": path.design.REG,
        "sources": [PINS[6250], PINS[6251]],
        "methods": timing.METHODS,
        "primary": "four",
        "layout": "Timing, history, method, segment as R6248. Costs and errors append seed, model and reader. Four and twelve are compared separately against the same fixed schedule. Protected adds an onset-eight condition to all original checks.",
    }, measure(avg, rate)


if __name__ == "__main__":
    io.save(DEST, *report())
