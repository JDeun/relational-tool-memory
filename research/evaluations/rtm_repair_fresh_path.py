"""R6229. Marginalize state trajectories without leaking changes into other tools."""

import numpy as np
import rtm_repair_fresh_kernel as kernel

data = kernel.data
io = data.io
PINS = data.PINS
DEST = data.file(6229, "fresh-path")
VARIANTS = ("local", "shared", "slowShared")


def simulate(k, r, world, pay, local):
    count, steps, tools = world.shape
    slots = tools if local else 1
    state = np.zeros((count, slots, k.shape[-1]))
    state[:, :, state.shape[-1] // 2] = 1
    prior = np.empty((*world.shape, k.shape[-1]))
    cost = np.empty((*world.shape, *r.shape[4:]))
    for t, j in np.ndindex(steps, tools):
        s = j if local else 0
        p = state[:, s]
        prior[:, t, j] = p
        for d, inspect in np.ndindex(2, 2):
            ids = np.flatnonzero((world[:, t, j] == d) & (pay[:, t, j] == inspect))
            if not len(ids):
                continue
            cost[ids, t, j] = np.einsum("bk,ksia->bsia", p[ids], r[j, d, inspect])
            state[ids, s] = p[ids] @ k[j, d, inspect]
    for z in (prior, state):
        np.testing.assert_allclose(z.sum(-1), 1, atol=1e-10, rtol=0)
    return prior, cost, state


def report():
    z = io.load(kernel.actions.DEST, PINS[6227])
    x = io.load(kernel.DEST, PINS[6228])
    out = {}
    for pre in data.COHORTS:
        for mode, (idx, local) in zip(
            VARIANTS, ((0, True), (0, False), (1, False)), strict=True
        ):
            p, c, s = simulate(
                x[pre + "_kernel"][idx],
                x[pre + "_cost"],
                z["world"],
                z["inspect"],
                local,
            )
            prefix = pre + "_" + mode + "_"
            out[prefix + "cost"] = c
            out[prefix + "last"] = s
            if local:
                out[prefix + "prior"] = p
            else:
                out[prefix + "mean"] = p @ kernel.GRID
    return {
        "run": 6229,
        "registration": data.REG,
        "sources": [PINS[6227], PINS[6228]],
        "variants": VARIANTS,
        "layout": "Costs by schedule, cycle, tool, seed, model, reader. Local prior keeps all 129 pre-request probabilities, shared variants store means. Last state by schedule and slot.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
