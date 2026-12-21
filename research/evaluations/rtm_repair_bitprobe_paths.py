"""R6719. Weight both ambiguous mechanisms equally within each paired path."""

import numpy as np
import rtm_repair_bitprobe_score as score

src = score.src
io = src.io
PINS = src.PINS
DEST = src.file(6719, "paths")
SEED = 671901
REPS = 10000
CONTROLS = (0, 2, 3)


def contrasts(x):
    values = x["middle"].copy()
    if (
        values.shape != (2, 5, 5, 2, 32)
        or x["full"].shape != values.shape
        or not np.isfinite(values).all()
        or not np.isfinite(x["full"]).all()
    ):
        raise ValueError("Invalid path layout")
    values[:, :, 0] = x["full"][:, :, 0]
    primary = values[:, :, [1, 4]].mean(2)
    metrics = np.stack(
        [
            primary,
            values[:, :, 0],
            values[:, :, 2],
            values[:, :, 3],
            values[:, :, 1],
            values[:, :, 4],
        ],
        2,
    )
    return values, metrics, metrics[:, 4:5] - metrics[:, CONTROLS]


def report():
    z = io.load(score.DEST, PINS[6717])
    check = io.load(src.file(6718, "verify"), PINS[6718])
    for k in ("error", "payError"):
        np.testing.assert_allclose(check[k], 0, atol=1e-12, rtol=0)
    np.testing.assert_array_equal(check["paid"], 360)
    values, metrics, diff = contrasts(z)
    state = z["settled"][4, [1, 4], [1, 3]]
    paths = np.concatenate([diff.reshape(-1, 64), state.reshape(2, 64)], axis=0)
    rng = np.random.default_rng(SEED)
    w = rng.multinomial(32, np.full(32, 1 / 32), size=(REPS, 2))
    band = np.quantile(w.reshape(REPS, 64) @ paths.T / 64, [0.025, 0.975], axis=0)
    return {
        "run": 6719,
        "registration": src.REG,
        "freeze": PINS[6716],
        "seed": SEED,
        "replicates": REPS,
        "sources": [PINS[k] for k in (6716, 6717, 6718)],
        "rules": score.pred.RULES,
        "controls": CONTROLS,
        "layout": "Level in scenario order. Primary is mean of swap and mirror within each path. Candidate minus controls for primary, stable, replacement, mixture, swap, mirror. Stable uses full paths. State probability after first 48 changed steps. Stratified percentile intervals.",
    }, {
        "level": values.mean((-1, -2)),
        "primary": metrics[:, :, 0].mean((-1, -2)),
        "path": diff,
        "center": diff.mean((-1, -2)),
        "interval": band[:, :-2].reshape(2, 2, 3, 6),
        "state": state.mean((-1, -2)),
        "stateInterval": band[:, -2:],
    }


if __name__ == "__main__":
    io.save(DEST, *report())
