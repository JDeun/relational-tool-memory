"""R7925. Integrate frozen votes across the factorial early and recent reliability grid."""

import numpy as np
import rtm_repair_memoparalleldecay_policy as p
from rtm_repair_memoretrust_score import adjusted

io, PINS, src = p.io, p.PINS, p.src
LOCK = "8ff65dc044c2da2fb07b74d3c3e104ac954301b7e0ae17eb55ebcb18bfe882b7"
COMMIT = "a9f07039f6dadcf5776fb5be7fd7acf548d62bc9"
DEST = p.file(7925, "score")


def outcomes(v, x):
    if v.shape != (2, 64, 2, 2, 2, 19) or not np.isin(v, [-1, 0, 1]).all():
        raise ValueError("Unexpected votes")
    np.testing.assert_array_equal(x["rates"], p.RATES)
    np.testing.assert_array_equal(x["old"], np.repeat(p.GRID, 5))
    np.testing.assert_array_equal(x["current"], np.tile(p.GRID, 5))
    actions = x["action"]
    if actions.shape != (5, 25, 4, 3, 2) or not (actions >= 0).all():
        raise ValueError("Expected a nonnegative schedule")
    np.testing.assert_allclose(actions.sum((-1, -2)), 1, rtol=0, atol=1e-12)
    # The deployment policy is independent of observed values. Both
    # temporal orders have equal weight, so integrate them before scoring.
    avg = v.reshape(2, 16, 8, 2, 2, 19).mean(2)
    g = np.zeros((2, 16, 5, 25, 19, actions.shape[2]))
    early, late = p.RATES.T
    for slot in range(3):
        u = x["current"][None, :] if slot == 1 else early[:, None]
        w = x["current"][None, :] if slot == 2 else late[:, None]
        for swap in range(2):
            for t, h, b in np.ndindex(2, 2, 2):
                mass = (u if h != t else 1 - u) * (w if b != t else 1 - w) / 2
                weight = actions[..., slot, swap] * mass[..., None]
                i, j = (b, h) if swap else (h, b)
                points = (1 + (1 - 2 * t) * avg[:, :, i, j]) / 2
                g += np.einsum("mfr,abp->mfabrp", points, weight)
    return g


def evaluate(z, x):
    g = outcomes(z["vote"], x)
    calls = x["action"][..., 1:, :].sum((-1, -2))
    a, b = x["old"], x["current"]
    sets = (a == b, a < b, a > b)
    hist = np.stack([g[:, :, :, s].mean((1, 2, 3)) for s in sets], 1)
    histcalls = np.stack([calls[:, s].mean((0, 1)) for s in sets])
    avg = g.mean((2, 3))
    out = {
        "groups": g,
        "summary": avg.mean(1),
        "byHistory": hist,
        "calls": calls,
        "historyCalls": histcalls,
    }
    for i, prefix in [(3, ""), (0, "mask_")]:
        gap = avg[:, :, i, :1] - avg[:, :, i, 1:]
        sig = adjusted(gap)
        guard = hist[:, :, i, :1] - hist[:, :, i, 1:]
        keep = (
            (gap.mean(1) >= 0.005 - 1e-12).all(1)
            & (sig <= 0.05).all(1)
            & (guard >= -0.01 - 1e-12).all((1, 2))
        )
        out.update(
            {
                prefix + k: v
                for k, v in {
                    "gain": gap.mean(1),
                    "adjusted": sig,
                    "guard": guard,
                    "keep": keep,
                }.items()
            }
        )
    return out


def report():
    if LOCK != PINS[7924]:
        raise ValueError("Changed forecasts")
    return {
        "run": 7925,
        "registration": p.REG,
        "sources": [PINS[7903], LOCK],
        "freeze": LOCK,
        "commit": COMMIT,
        "layout": "Model, family, pair, early/recent history, method, rule. byHistory and historyCalls order stable, rising error, falling error. Primary path 3, descriptive 0.",
    }, evaluate(io.load(src.file(7903, "policy"), PINS[7903]), io.load(p.DEST, LOCK))


if __name__ == "__main__":
    io.save(DEST, *report())
