"""R6204. Run the eight 129-state policies on the same eighteen paths."""

import numpy as np
import rtm_repair_scale_policy as policy
import rtm_repair_switch_dense as dense

online = dense.online
kernel = online.kernel
plan = policy.plan
io = plan.io
PINS = plan.PINS
DEST = plan.base.data.file(6204, "scale-online")


def roll(k, r, world, grid):
    kt, rt = online.flatten(k, r)
    state = np.zeros((kt.shape[1], len(world), len(grid)))
    state[..., len(grid) // 2] = 1
    path = []
    for mode in world.T:
        value = np.empty((*state.shape[:-1], 2))
        mass = state @ grid
        for j in (0, 1):
            rows = np.flatnonzero(mode == j)
            current = state[:, rows]
            value[:, rows] = current @ rt[j]
            state[:, rows] = current @ kt[j]
        path.append(online.pack(value.transpose(1, 0, 2), mass.T, mode))
    np.testing.assert_allclose(state.sum(-1), 1, rtol=0, atol=1e-10)
    return np.stack(path, 1).reshape(*world.shape, *k.shape[1:4], 4), state.transpose(
        1, 0, 2
    )


def report():
    a = io.load(plan.DEST, PINS[6200])
    p = io.load(policy.DEST, PINS[6203])
    old = io.load(dense.DEST, PINS[6196])
    prev, s, b = kernel.prepare()
    world = a["world"].reshape(-1, 128)
    out = {}
    for pre in plan.COHORTS:
        data = {
            "fine": a["grid"],
            pre + "_dense": p[pre + "_decisions"],
            pre + "_witness": prev[pre + "_witness"],
        }
        k, r = kernel.build(pre, data, s, b, dense=True)
        y, last = roll(k, r, world, a["grid"])
        np.testing.assert_allclose(
            y[:6].take([3, 4, 7], axis=-2), old[pre + "_metrics"], atol=2e-11, rtol=0
        )
        out[pre + "_kernel"] = k
        out[pre + "_reward"] = r
        out[pre + "_last"] = last
        out[pre + "_metrics"] = y
    return {
        "run": 6204,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6200, 6203, 6196, 6193, 6175, 6180)],
        "arms": policy.ARMS,
        "metrics": online.METRICS,
        "layout": "Eighteen schedules, time, seed, model, arm, metric. Last merges seed, model, arm into a single axis. Transition and reward axes follow R6194.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
