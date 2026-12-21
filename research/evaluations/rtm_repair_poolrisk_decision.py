"""R6867. Equal-budget acquisition, blind transfer and adverse transfer guards."""

import numpy as np
import rtm_repair_poolrisk_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6867, "decision")
SEED = 686203


def evaluate(score, policy):
    a = score["rate"]
    if (
        a.shape != (2, 256, 3, 2, 8, 8)
        or not np.isfinite(a).all()
        or a.min() < -1e-12
        or a.max() > 1 + 1e-12
        or not policy["restored"]
        or not 0 <= score["maxError"] <= 1e-12
    ):
        raise ValueError("Inconsistent replay")
    values = a.mean(-1)
    avg = values.mean(1)
    rng = np.random.default_rng(SEED)
    gap = []
    bands = []
    draws = rng.multinomial(256, np.full(256, 1 / 256), size=(2, 10000))
    for controls in (slice(3, None), slice(1, 3)):
        diff = values[..., 0:1] - values[..., controls]
        gap.append(diff.mean(1).min(-1))
        bounds = []
        for j in range(2):
            reps = (draws[j] @ diff[j].reshape(256, -1) / 256).reshape(
                10000, *diff[j].shape[1:]
            )
            bounds.append(np.quantile(reps.min(-1), [0.025, 0.975], axis=0))
        bands.append(np.stack(bounds, axis=1))
    gap = np.stack(gap)
    bands = np.stack(bands, axis=1)
    passed = (gap[:, :, 0] >= np.array([0.01, 0.005])[:, None, None] - 1e-12) & (
        bands[0, :, :, 0] > 0
    )
    safe = gap[0, :, 1:] >= -0.01 - 1e-12
    mae = abs(score["risk"][..., None] - policy["rho"][:, :, None, :]).mean(1)
    return {
        "rate": avg,
        "gap": gap,
        "interval": bands,
        "passed": passed,
        "screen": passed.all((1, 2)),
        "guard": safe,
        "transferable": np.asarray(safe.all() and passed.all()),
        "mae": mae,
        "wrong": score["wrong"].mean((1, -1)),
        "fixed": 3 + avg[..., 3:].argmax(-1),
        "budget": 1 + avg[..., 1:3].argmax(-1),
    }


def report():
    s = io.load(src.file(6866, "score"), PINS[6866])
    p = io.load(src.file(6864, "policy"), PINS[6864])
    return {
        "run": 6867,
        "registration": REG,
        "sources": [PINS[n] for n in (6864, 6866)],
        "seed": SEED,
        "cases": src.CASES,
        "models": src.MODELS,
        "methods": src.METHODS,
        "layout": "Rates by panel, transfer, model, method. Gaps prepend fixed and alternative acquisition groups. 10000 paired environment bootstraps, each reselects the strongest competitor. Passed tests shared risk. Guard tests unrelated and opposite risk.",
    }, evaluate(s, p)


if __name__ == "__main__":
    io.save(DEST, *report())
