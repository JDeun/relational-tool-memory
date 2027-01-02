"""R6681. Paired path uncertainty, conditional on fixed wording and bodies."""

import numpy as np
import rtm_repair_crossbody_score as score

data = score.data
io = data.io
PINS = data.PINS
DEST = data.file(6681, "paths")
SEED = 668101
METRICS = (
    "vsOff",
    "vsBestDirect",
    "vsNoHistory",
    "vsSharedTangent",
    "vsFitTangent",
    "textLoss",
    "lossReductionVsOrder",
    "textAccuracy",
    "recovery",
)


def differences(x):
    # replicate, model, seed, gate, reader, condition, population, metric
    v = x[:, :, :, 0]
    internal = v[:, :, :, 1]
    recovery = internal[..., 0]
    against = v[..., 0]
    direct = against[:, :, :, 2:6].max(3)
    return np.stack(
        [
            recovery - against[:, :, :, 0],
            recovery - direct,
            recovery - against[:, :, :, 6],
            recovery - against[:, :, :, 4],
            recovery - against[:, :, :, 5],
            internal[..., 1],
            x[:, :, :, 1, 1, ..., 1] - internal[..., 1],
            internal[..., 2],
            recovery,
        ],
        axis=3,
    ).mean((2, -1))


def bootstrap(x, draws=10000):
    if (
        x.shape != (2, 2, 2, 7, 4, 2, 16, 4)
        or not np.isfinite(x).all()
        or draws < 100
        or draws % 100
    ):
        raise ValueError("Expected complete paired paths")
    rng = np.random.default_rng(SEED)
    reps = []
    for _ in range(draws // 100):
        w = np.zeros((100, 2, 16))
        for k in range(2):
            w[:, :, k::2] = rng.multinomial(8, np.full(8, 1 / 8), size=(100, 2))
        y = np.einsum("bgp,...gpi->b...gi", w, x) / 16
        reps.append(differences(y))
    values = np.concatenate(reps)
    return {
        "center": differences(x.mean(-2)[None])[0],
        "interval": np.quantile(values, [0.025, 0.975], axis=0),
        "se": values.std(0, ddof=1),
    }


def report():
    v = io.load(score.DEST, PINS[6678])
    y = v["metric"][:, :, :2, :, score.PRIMARY].mean(4)
    out = bootstrap(y)
    np.testing.assert_allclose(
        out["center"], differences(v["fresh"][None, :, :, :2])[0], rtol=0, atol=1e-12
    )
    return {
        "run": 6681,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[6678]],
        "seed": SEED,
        "draws": 10000,
        "metrics": METRICS,
        "layout": "Model, metric, condition. Jointly draw 16 paths within population and starting parity, retaining both seeds and models on every draw. Best fixed direct head reselected within each seed and population. Conditional on prompts, trained probes and simulator.",
    }, out


if __name__ == "__main__":
    io.save(DEST, *report())
