"""R6233. Fixed search grid for tool-local retention on the original change window."""

from itertools import product

import numpy as np
import rtm_repair_fresh_detail as base

REG = "a9da9f309a7f1527d3d9e68429d4fdfec6808918"
data = base.data
io = base.io
PINS = base.PINS
path = base.path
kernel = path.kernel
DEST = data.file(6233, "cap-grid")
HAZARDS = (0.0, 0.005, 0.02, 0.08)
BOUNDS = (0, 4, 8, 12, 16, 24, 32, 48)
OPTIONS = tuple(product(HAZARDS, BOUNDS))


def bounded(k, b):
    # Bounds lie on grid points. Collapse each tail into its endpoint.
    if not isinstance(b, (int, np.integer)) or not 0 <= b < 64 or k.shape[-1] != 129:
        raise ValueError("Expected an integer bound in [0,63]")
    if b == 0:
        return k
    z = k.copy()
    z[..., b] = k[..., : b + 1].sum(-1)
    z[..., -1 - b] = k[..., -1 - b :].sum(-1)
    z[..., :b] = 0
    z[..., -b:] = 0
    return z


def matrices(z, x, pre, hazard):
    k = np.empty((3, 2, 2, 129, 129))
    for j in range(3):
        ids = z[pre + "_tool"] == j
        w = z[pre + "_w"][ids]
        tr = kernel.process.transfers(kernel.GRID, x[pre + "_p"][ids], hazard)
        for d, pay in np.ndindex(2, 2):
            event = kernel.condition(j, z, w[:, ::-1] if d else w)
            acts = np.full((len(w), 129), 2 * pay, np.uint8)
            k[j, d, pay] = kernel.process.transition(acts, kernel.GRID, event, tr)[0]
    return k


def development(z, x, r, pre):
    # Store only the primary reader. Other policies are evaluated after selection.
    results = []
    costs = r[pre + "_cost"][..., :1]
    for h in HAZARDS:
        k = matrices(z, x, pre, h)
        if h == 0.02:
            np.testing.assert_allclose(k, r[pre + "_kernel"][0], atol=1e-12, rtol=0)
        for b in BOUNDS:
            _, v, _ = path.simulate(
                bounded(k, b), costs, z["world"], z["inspect"], True
            )
            avg, win, other = base.summary(v)
            if other.max() > 1e-11:
                raise ValueError("Tool state leaked")
            results.append(np.concatenate([avg, win])[..., 0])
    return np.stack(results)


def report():
    x, z, r, t = [
        io.load(m.DEST, PINS[n])
        for n, m in (
            (6226, kernel.policy),
            (6227, kernel.actions),
            (6228, kernel),
            (6231, base),
        )
    ]
    all_results = np.stack([development(z, x, r, pre) for pre in data.COHORTS], 1)
    expected = np.concatenate([t["avg"][:, 0], t["windows"][:, 0]], axis=1)[..., 0]
    np.testing.assert_allclose(
        all_results[OPTIONS.index((0.02, 0))], expected, atol=1e-11, rtol=0
    )
    return {
        "run": 6233,
        "registration": REG,
        "sources": [PINS[n] for n in (6226, 6227, 6228, 6231)],
        "layout": "Option (hazard and integer minimum k), cohort, interval, seed, model. Intervals stable, local-change full stream, first eight reversed, reversed section, first eight recovered, recovered section.",
    }, {"options": np.array(OPTIONS), "values": all_results}


if __name__ == "__main__":
    io.save(DEST, *report())
