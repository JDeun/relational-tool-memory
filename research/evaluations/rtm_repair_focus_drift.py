"""R6407. Keep latent history fixed and switch source reliability before use."""

import numpy as np
import rtm_repair_focus_score as score

io = score.io
PINS = score.PINS
REG = "79c583d9228f355920a9b030fda9c6c0699f9c24"
DEST = score.data.file(6407, "drift")
GRID = np.array([0, 2, 5, 8, 10, 12, 15, 18, 20]) / 20
FIXED = ("keep", "ignore", "reverse")


def maps(context):
    rows = {tuple(c): i for i, c in enumerate(context)}
    if len(rows) != len(context):
        raise ValueError("Context collision")
    stay = np.arange(len(rows))
    ignore = [rows[(*r[:4], 2)] for r in context]
    reverse = [rows[(*r[:4], 4 - r[4])] for r in context]
    switch = [rows[(*r[:3], 1 - r[3], r[4])] for r in context]
    return np.array([stay, ignore, reverse]), np.array(switch)


def report():
    c, z, b, v, _, p, _ = score.inputs()
    raw = io.load(score.DEST, PINS[6402])
    lookup, switch = maps(z["context"])
    np.testing.assert_array_equal(z["weight"][switch], z["weight"][lookup[2]])
    np.testing.assert_array_equal(z["target"][switch], z["target"])
    # Runtime channels see the remapped *interpretation* of the count. The
    # distribution of the observed context and actual rule stays unchanged.
    endpoints = []
    for w in (z["weight"], z["weight"][switch]):
        methods = []
        for ix in lookup:
            chosen = {"policy": b["policy"][:, ix]}
            rows = {"index": v["index"][:, :, ix]}
            result = score.aggregate(c, z, chosen, rows, w, raw["payoff"], p["part"])
            methods.append(result[..., -1, :])
        endpoints.append(np.stack(methods, axis=3))
    lo, hi = endpoints
    np.testing.assert_allclose(
        lo[:, :, :, 0], raw["rate"][:, :, :, 0, -1], rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(lo, hi[:, :, :, ::-1], rtol=0, atol=1e-12)
    rates = np.stack([lo * (1 - r) + hi * r for r in GRID], axis=3)
    return {
        "run": 6407,
        "registration": REG,
        "sources": [PINS[n] for n in (6376, 6378, 6380, 6383, 6400, 6402)],
        "methods": FIXED,
        "layout": "Both outputs correct by model, seed, reader, drift probability, handling of the audit count, mechanism. Context lookup controls inference only. Switch maps to the opposite episode in the likelihood.",
    }, {"grid": GRID, "lookup": lookup, "switch": switch, "rate": rates}


if __name__ == "__main__":
    io.save(DEST, *report())
