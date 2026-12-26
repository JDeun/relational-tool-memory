"""R8861. Preserve prior choices and freeze separate request and arm schedules."""

import numpy as np
import rtm_repair_memodaylifetime_data as data
import rtm_repair_memodaynotice_data as notice


def report():
    choice = notice.read(8854)["choice"]
    if (
        choice.shape != (64,)
        or choice.dtype != np.int64
        or not np.isin(choice, [0, 1]).all()
    ):
        raise ValueError("Expected one frozen tool choice per policy")
    requests = np.random.default_rng(886001)
    arms = np.random.default_rng(886002)
    return {
        "run": 8861,
        "registration": data.REG,
        "sources": [data.PINS[8854]],
        "seeds": [886001, 886002],
        "arms": data.ARMS,
        "layout": (
            "R8854 source choices. Sequence maps each execution slot to the original "
            "request for that policy. Order gives the six arms per eight-policy block."
        ),
    }, {
        "choice": choice,
        "sequence": np.stack([requests.permutation(4) for _ in range(64)]),
        "order": np.stack([arms.permutation(6) for _ in range(8)]),
    }


if __name__ == "__main__":
    data.io.save(data.file(8861, "extra"), *report())
