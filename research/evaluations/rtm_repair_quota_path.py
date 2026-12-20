"""R6215. One shared prior per schedule and phase across all four fits."""

import numpy as np
import rtm_repair_quota_risk as risk

rule = risk.rule
io = rule.io
PINS = rule.PINS
DEST = rule.plan.base.data.file(6215, "quota-path")


def propagate(world, mask, k, r):
    shape = (*world.shape[:-1], len(mask))
    mass = np.zeros((*shape, k.shape[-1]))
    mass[..., k.shape[-1] // 2] = 1
    states = []
    values = []
    for t in range(world.shape[-1]):
        d = world[..., t, None]
        pay = mask[:, t].astype(int)
        states.append(mass)
        values.append(np.einsum("...k,...ijkm->...ijm", mass, r[d, pay]))
        mass = np.einsum("...k,...kj->...j", mass, k[d, pay])
    before = np.stack(states, axis=-2)
    for x in (mass, before):
        np.testing.assert_allclose(x.sum(-1), 1, atol=1e-10, rtol=0)
    return before, np.stack(values, axis=3), mass


def report():
    a = io.load(rule.DEST, PINS[6213])
    z = io.load(risk.DEST, PINS[6214])
    out = {}
    for pre in rule.plan.COHORTS:
        q, y, last = propagate(
            a["world"], a["mask"], z[pre + "_kernel"], z[pre + "_reward"]
        )
        np.testing.assert_allclose(y[..., 9].sum(3), 32, atol=1e-10, rtol=0)
        out[pre + "_prior"] = q
        out[pre + "_value"] = y
        out[pre + "_last"] = last
    return {
        "run": 6215,
        "registration": rule.REG,
        "sources": [PINS[6213], PINS[6214]],
        "layout": "Timing, environment and starting direction, phase, time, then state for prior, seed, model and R6214 metrics for value. Last excludes time.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
