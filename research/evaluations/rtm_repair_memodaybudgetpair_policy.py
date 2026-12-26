"""R8823. Expected routing probabilities under exactly three paired runs per block."""

import numpy as np
import rtm_repair_memodaybudgetpair_data as data
import rtm_repair_memodaypush_data as room
import rtm_repair_memodayserve_data as locker


def allocate(called):
    if (
        called.shape != (64,)
        or not np.isin(called, [0, 1]).all()
        or not (called.reshape(8, 8).sum(1) == 3).all()
    ):
        raise ValueError("Need exactly three checks per template")
    weights = np.zeros((6, 64, 3))
    weights[0, :, 0] = 1.0
    weights[1:, :, 2] = [
        np.zeros(64),
        np.ones(64),
        called,
        np.full(64, 3 / 8),
        np.where(called, 0.0, 3 / 5),
    ]
    weights[1:, :, 1] = 1 - weights[1:, :, 2]
    return weights


def report():
    return {
        "run": 8823,
        "registration": data.REG,
        "sources": [data.PINS[i] for i in (8763, 8813)],
        "layout": "Locker/room by direct, copy, pair, verified, uniform, unverified by policy and direct/copy/pair. Marginals of exactly 3 of 8 policies for the last three schedules.",
    }, {
        "weights": np.stack(
            [allocate(locker.read(8763)["calls"]), allocate(room.read(8813)["calls"])]
        )
    }


if __name__ == "__main__":
    data.io.save(data.file(8823, "policy"), *report())
