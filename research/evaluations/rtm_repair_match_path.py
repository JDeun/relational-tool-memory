"""R6210. Propagate one shared evidence path per inspector across all readers."""

import numpy as np
import rtm_repair_match_risk as risk

plan = risk.plan
active = risk.active
io = plan.io
PINS = plan.PINS
DEST = plan.plan.base.data.file(6210, "match-path")


def paths(k, r, world):
    # Flatten all readout metrics into one reward tensor on a single state.
    values = r.swapaxes(-3, -2).reshape(*k.shape[:-1], -1)
    kt, rt = (k.reshape(2, -1, 129, 129), values.reshape(2, -1, 129, 27))
    state = np.zeros((kt.shape[1], len(world), 129))
    state[..., 64] = 1
    scores = []
    for mode in world.T:
        value = np.zeros((*state.shape[:-1], 27))
        for direction in (0, 1):
            idx = np.flatnonzero(mode == direction)
            current = state[:, idx]
            value[:, idx] = current @ rt[direction]
            state[:, idx] = current @ kt[direction]
        scores.append(value.transpose(1, 0, 2))
    np.testing.assert_allclose(state.sum(-1), 1, atol=1e-10, rtol=0)
    return np.stack(scores, 1).reshape(*world.shape, 2, 2, 5, 9, 3), state.transpose(
        1, 0, 2
    ).reshape(len(world), 2, 2, 5, 129)


def report():
    a, z, p = [
        io.load(m.DEST, PINS[n])
        for n, m in ((6200, plan.plan), (6204, active), (6209, risk))
    ]
    world = a["world"].reshape(-1, 128)
    out = {}
    for pre in plan.plan.COHORTS:
        k = z[pre + "_kernel"].take(plan.SOURCES, axis=3)
        y, last = paths(k, p[pre + "_risk"], world)
        prev = z[pre + "_metrics"]
        end = z[pre + "_last"].reshape(18, 2, 2, 8, 129)
        np.testing.assert_allclose(
            last, end.take(plan.SOURCES, axis=3), atol=2e-11, rtol=0
        )
        for n, index in enumerate(plan.SOURCES):
            np.testing.assert_allclose(
                y[..., n, index, :2], prev[..., index, :2], atol=2e-11, rtol=0
            )
        np.testing.assert_array_equal(
            y[..., 1], np.broadcast_to(y[..., 0:1, 1], y[..., 1].shape)
        )
        out[pre + "_metrics"] = y
        out[pre + "_last"] = last
    return {
        "run": 6210,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6200, 6204, 6209)],
        "layout": "Path, time, seed, model, inspector, reader and metrics from R6209. Last is the common final state by path, seed, model, inspector.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
