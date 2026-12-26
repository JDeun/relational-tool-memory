"""R6195. Propagate exact distributions through each hidden time schedule."""

import numpy as np
import rtm_repair_switch_kernel as kernel

plan = kernel.plan
io = plan.io
PINS = plan.PINS
DEST = plan.data.file(6195, "switch-online")
METRICS = ("failure", "purchase", "cost", "trueDirectionMass")


def propagate(k, r, world, start):
    worlds, steps = world.shape
    state = np.zeros((worlds, *k.shape[1:3]))
    state[..., start] = 1
    before = np.empty((worlds, steps, *k.shape[1:3]))
    value = np.empty((*before.shape[:3], 2))
    for t, directions in enumerate(world.T):
        before[:, t] = state
        value[:, t] = np.einsum("sak,sakm->sam", state, r[directions])
        state = np.einsum("sak,sakj->saj", state, k[directions])
    for mass in (before, state):
        np.testing.assert_allclose(mass.sum(-1), 1, atol=1e-10, rtol=0)
    return before, value, state


def pack(values, normal, world):
    true = np.where(world[..., None] == 0, normal, 1 - normal)
    cost = values[..., 0] + 0.04 * values[..., 1]
    return np.concatenate((values, cost[..., None], true[..., None]), -1)


def flatten(k, r):
    states = k.shape[-1]
    return k.reshape(2, -1, states, states), r.reshape(2, -1, states, 2)


def paths(k, r, grid, world):
    steps = propagate(*flatten(k, r), world, len(grid) // 2)
    before, values, after = steps
    metrics = pack(values, before @ grid, world)
    return (metrics.reshape(*world.shape, *k.shape[1:4], 4), before, after)


def report():
    a = io.load(plan.DEST, PINS[6193])
    z = io.load(kernel.DEST, PINS[6194])
    out = {}
    for pre in plan.COHORTS:
        m, q, last = paths(
            z[pre + "_kernel"], z[pre + "_reward"], a["grid"], a["schedule"]
        )
        out[pre + "_metrics"] = m
        out[pre + "_before"] = q
        out[pre + "_last"] = last
    return {
        "run": 6195,
        "registration": plan.REG,
        "sources": [PINS[n] for n in (6193, 6194)],
        "metrics": METRICS,
        "layout": "Metrics by schedule, time, seed, model, arm, metric. Before and last fold seed, model and arm together before the state axis.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
