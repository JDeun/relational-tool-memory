"""R6243. Interleaved tool processes with exactly one causal check every four."""

import numpy as np
import rtm_repair_cap_challenge as prior
import rtm_repair_timing_kernel as kernel

train = kernel.train
fresh = train.fresh
io = train.io
PINS = train.PINS
DEST = train.data.file(6243, "timing-path")
WINDOWS = ((12, 40), (20, 44))


def simulate(k, c, r, world):
    n = len(world)
    states = np.zeros((n, 3, 2, 129))
    states[:, :, 1, 64] = 1
    purchase = np.empty(world.shape)
    cost = np.empty((*world.shape, *c.shape[-3:]))
    normal = np.empty(world.shape)
    for t, j in np.ndindex(64, 3):
        p = states[:, j]
        normal[:, t, j] = p.sum(1) @ train.G
        for d in range(2):
            ii = np.flatnonzero(world[:, t, j] == d)
            idx = j, d, t % 4
            purchase[ii, t, j] = np.einsum("bak,ak->b", p[ii], r[idx])
            cost[ii, t, j] = np.einsum("bak,aksim->bsim", p[ii], c[idx])
            states[ii, j] = np.einsum("bak,akvl->bvl", p[ii], k[idx])
        np.testing.assert_allclose(states[:, j].sum((1, 2)), 1, atol=1e-10, rtol=0)
    np.testing.assert_allclose(
        purchase.reshape(n, 16, 4, 3).sum(2), 1, atol=1e-10, rtol=0
    )
    return cost, purchase, normal, states


def report_for(run, registration, source, source_run, windows=WINDOWS):
    q, z, r = [
        io.load(m.DEST, PINS[n])
        for n, m in ((source_run, source), (6227, fresh.actions), (6228, fresh))
    ]
    world = np.stack([prior.shift(z["params"], a, b) for a, b in windows])
    out = {"world": world}
    for pre in train.data.COHORTS:
        for arm, name in enumerate(kernel.plan.METHODS[:-1]):
            rows = [
                simulate(
                    q[pre + "_kernel"][arm],
                    q[pre + "_cost"][arm],
                    q[pre + "_rate"][arm],
                    w[::4],
                )
                for w in world
            ]
            for key, values in zip(
                ("cost", "purchase", "normal", "last"),
                zip(*rows, strict=True),
                strict=True,
            ):
                out[pre + "_" + name + "_" + key] = np.stack(values)
        fixed = []
        for w in world:
            _, v, _ = prior.grid.path.simulate(
                r[pre + "_kernel"][0], r[pre + "_cost"], w, z["inspect"], True
            )
            fixed.append(v.reshape(8, 4, *v.shape[1:]).mean(1))
        out[pre + "_fixed_cost"] = np.stack(fixed)
    return {
        "run": run,
        "registration": registration,
        "sources": [PINS[n] for n in (source_run, 6227, 6228)],
        "windows": windows,
        "layout": "Timing, scenario (stable then one changed group, two starts each), cycle, tool. Cost adds seed, model and reader. Fixed averages all phases. Other methods choose online, so no phase average is needed. World retains four copies per start.",
    }, out


def report():
    return report_for(6243, train.REG, kernel, 6242)


if __name__ == "__main__":
    io.save(DEST, *report())
