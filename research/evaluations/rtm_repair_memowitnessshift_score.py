"""R8018. Exact sensitivity of selective verification under unrestricted reweighting."""

import numpy as np
import rtm_repair_memowitnessshift_policy as p

io, PINS = p.io, p.PINS
LOCK = "7dd15dde6450850fe0821e9522d635d02b4c95c86b31181161142bb2a6889cfa"
COMMIT = "163050929531252ec52dc2eab008ba1b253f9d98"
DEST = p.file(8018, "score")
TOL = 1e-12


def evaluate(x, y):
    g = y["groups"][:, :, :, 0, :]
    calls = np.broadcast_to(y["calls"], (1, 16, 4, 6))
    values = np.concatenate([g, -calls], axis=0)
    a, b = x["pairs"].T
    changes = np.moveaxis(values[..., a] - values[..., b], -1, 0)
    uniform = changes.mean((2, 3))
    arms = (changes.mean(2), changes.mean(3), changes.reshape(3, 3, -1))
    low = np.stack([v.min(-1) for v in arms], 1)
    high = np.stack([v.max(-1) for v in arms], 1)
    start = uniform[:, None, :]
    target = x["limits"][:, None, :]
    # Fraction e of arbitrary mass gives worst case (1-e) * start + e * low.
    r = np.divide(
        start - target, start - low, out=np.zeros_like(low), where=start > low
    )
    radius = np.where(low + TOL >= target, 1, np.clip(r, 0, 1))
    return {
        "uniform": uniform,
        "passUniform": uniform + TOL >= x["limits"],
        "radius": radius,
        "low": low,
        "high": high,
        "safeRadius": radius.min(2),
    }


def report():
    if PINS[8017] != LOCK:
        raise ValueError("Changed distribution criteria")
    x = io.load(p.DEST, LOCK)
    y = io.load(p.budget.file(8015, "score"), PINS[8015])
    return {
        "run": 8018,
        "registration": p.REG,
        "sources": [PINS[8015], PINS[8017]],
        "commit": COMMIT,
        "freeze": LOCK,
        "layout": "Rule pair, mixture over check rates/fields/joint, then Qwen and Gemma accuracy gain and expected calls saved. Uniform and passUniform omit the mixture axis. Radius zero may denote failure at uniform. safeRadius requires all three criteria.",
    }, evaluate(x, y)


if __name__ == "__main__":
    io.save(DEST, *report())
