"""R6441. Marginals for two independently drawn source histories."""

import numpy as np
import rtm_repair_factor_score as previous

PINS = previous.PINS
io = previous.io
REG = "fae7eb716c1744b6db7abfce61872250d3fa492a"


def file(n, tag):
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-source-{tag}.json"


DEST = file(6441, "mass")


def report():
    _, z, q, _, d, v, _, _ = previous.score.inputs()
    w = io.load(previous.mix.DEST, PINS[6437])
    r = io.load(previous.DEST, PINS[6438])
    sa = previous.score
    cell = sa.branch_mass(z, q["reply"][0], z["weight"] / z["weight"].sum())
    a, b = [sa.table(v, 32, x)[:, 1, 1] for x in (cell, cell[d["switch"]])]
    groups = []
    for grid in (sa.GRID, previous.priority.opposite.cluster.split.GRID):
        p = sa.history.infer(32, grid)["mass"]
        x = (p * (1 - grid[:, None])).mean(0)
        y = (p * grid[:, None]).mean(0)
        groups.append(np.einsum("i,iuv->uv", x, a) + np.einsum("i,iuv->uv", y, b))
    cases = np.stack(groups)
    mass = cases.sum(-1)
    delta = cases[..., 0] - cases[..., 1]
    np.testing.assert_allclose(mass.sum(-1), 1, rtol=0, atol=1e-12)
    np.testing.assert_allclose(delta, r["group"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(delta.sum(-1), 0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(mass @ w["sign"].astype(float), 0, rtol=0, atol=1e-12)
    return {
        "run": 6441,
        "registration": REG,
        "sources": [
            PINS[n]
            for n in (6376, 6378, 6401, 6402, 6407, 6412, 6413, 6418, 6437, 6438)
        ],
        "layout": "Joint mass of channel and direction per source by population group. Independent product across the two sources, including independent drift.",
    }, {"cases": cases, "mass": mass, "delta": delta, "sign": w["sign"]}


if __name__ == "__main__":
    io.save(DEST, *report())
