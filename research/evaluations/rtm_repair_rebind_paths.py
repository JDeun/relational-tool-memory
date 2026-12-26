"""R6713. Pair all contexts and both readers on resampled paths."""

import numpy as np
import rtm_repair_rebind_score as score

src = score.src
io = src.io
PINS = src.PINS
DEST = src.file(6713, "paths")
SEED = 671301
REPS = 10000


def contrasts(x):
    values = x["middle"].copy()
    if (
        values.shape != (2, 6, 5, 2, 32)
        or x["full"].shape != values.shape
        or not np.isfinite(values).all()
        or not np.isfinite(x["full"]).all()
    ):
        raise ValueError("Invalid paths")
    values[:, :, 0] = x["full"][:, :, 0]
    return values, values[:, 5:6] - values[:, [1, 4]]


def report():
    z = io.load(score.DEST, PINS[6711])
    check = io.load(src.file(6712, "verify"), PINS[6712])
    for k in ("probError", "payError", "gapError"):
        np.testing.assert_allclose(check[k], 0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(check["paid"], 360)
    values, diff = contrasts(z)
    state = z["settled"][[1, 2], [1, 2]]
    paths = np.concatenate([diff.reshape(-1, 64), state.reshape(2, 64)], axis=0)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(32, np.full(32, 1 / 32), size=(REPS, 2))
    band = np.quantile(w.reshape(REPS, 64) @ paths.T / 64, [0.025, 0.975], axis=0)
    return {
        "run": 6713,
        "registration": src.REG,
        "freeze": PINS[6710],
        "seed": SEED,
        "replicates": REPS,
        "sources": [PINS[k] for k in (6710, 6711, 6712)],
        "rules": score.pred.RULES,
        "layout": "Level by reader, rule and condition. Rebinding minus source trust and sign-only. Full path only for stable, otherwise on changed interval. Mean true state probability after first 48 changed steps. Population-stratified paired path percentile intervals.",
    }, {
        "level": values.mean((-1, -2)),
        "path": diff,
        "center": diff.mean((-1, -2)),
        "interval": band[:, :-2].reshape(2, 2, 2, 5),
        "state": state.mean((-1, -2)),
        "stateInterval": band[:, -2:],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
