"""R8775. Freeze service requirements and matching output traces."""

import numpy as np
import rtm_repair_memodayarrival_data as data
import rtm_repair_memodayserve_data as prior


def report():
    raw = [prior.read(n) for n in (8765, 8766)]
    for item in raw:
        np.testing.assert_array_equal(*item["pred"])
    times = np.stack([item["completedMs"] for item in raw])
    steps = np.diff(times[:, 0], axis=-1, prepend=0.0)
    batch = times[:, 1, ..., -1]
    if np.any(steps <= 0) or np.any(batch <= 0):
        raise ValueError("Nonpositive service time")
    return {
        "run": 8775,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8765, 8766)],
        "arms": data.ARMS,
        "layout": "Per-order serial service times and four-order simultaneous service requirement, in ms. No inter-policy queue.",
    }, {
        "steps": steps,
        "batch": batch,
        "gaps": np.asarray([0, 5, 10, 15, 20, 25, 30, 40, 60, 80, 120], float),
    }


if __name__ == "__main__":
    data.io.save(data.file(8775, "policy"), *report())
