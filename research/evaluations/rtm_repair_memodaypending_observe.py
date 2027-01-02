"""R8800. Reveal scheduled outcomes after the strict decisions lock."""

import numpy as np
import rtm_repair_memodaypending_data as data


def report():
    truth = data.generate(1)
    logs = data.read(8799)
    for k, v in data.prior.read(8792).items():
        np.testing.assert_array_equal(truth[k][0], v)
    np.testing.assert_array_equal(
        logs["seen"], np.where(logs["calls"], truth["probe"][:, None], -1)
    )
    return {
        "run": 8800,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8792, 8798, 8799)],
    }, truth


if __name__ == "__main__":
    data.io.save(data.file(8800, "observe"), *report())
