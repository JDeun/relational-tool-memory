"""R9424. Isolate the first-call effect of the distinct-address check."""

import numpy as np
import rtm_repair_memodaydistinct_measure as m
from rtm_repair_memodayrestart_score import evaluate as evaluate_arm


def evaluate(r):
    sample = np.random.default_rng(942401).integers(32, size=(4096, 32))
    parts = [
        evaluate_arm({k: r[k][j] for k in ("wall", "cpu", "prep")}, 942401)
        for j in (0, 1)
    ]
    out = {k: np.stack([arm[k] for arm in parts]) for k in parts[0]}
    first = r["prep"][:, :, 0, 2, 0]
    means = first.mean(1)
    ratio = means[1] / means[0]
    draws = first[:, sample].mean(2)
    bounds = np.percentile(draws[1] / draws[0], [2.5, 97.5])
    return out | {
        "firstRatio": np.asarray(ratio),
        "bounds": bounds,
        "loads": r["loaded"][:, :, 0].sum(1),
        "faster": np.asarray(means[1] < 1000000 and bounds[1] <= 0.1),
    }


def report():
    return {
        "run": 9424,
        "registration": m.REG,
        "sources": [m.PINS[9423]],
        "seed": 942401,
        "layout": "R9421 costs per variant using paired worker groups. Time in us. First ratio compares mean set preparation to mean unique preparation. Loads count workers with numpy.ma present before and after first compact build. Timing gates conditional on independent equality checks.",
    }, evaluate(m.read(9423))


if __name__ == "__main__":
    m.io.save(m.file(9424, "score"), *report())
