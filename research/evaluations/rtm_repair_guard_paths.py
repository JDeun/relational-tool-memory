"""R6650. Conditional paired uncertainty with best-reader reselection per draw."""

import numpy as np
import rtm_repair_guard_score as score

data = score.data
policy = score.policy
PINS = data.PINS
io = data.io
DEST = data.file(6650, "paths")
METRICS = (
    "actionVsPrevious",
    "lossReduction",
    "actionVsDirect",
    "actionVsFixed",
    "actionVsNoInteraction",
    "actionVsNewTanh",
    "actionVsNoHistory",
    "literalNetVsPrevious",
)
REPS = 10000
SEED = 665001


def contrast(y):
    # Replicate, backbone, training seed, reader or auxiliary metric, condition, population
    main = y[:, :, :, policy.MAIN]
    return np.stack(
        [
            main - y[:, :, :, 0],
            y[:, :, :, 39],
            *[
                main - np.take(y, k, axis=3).max(3)
                for k in (policy.DIRECT, policy.FIXED)
            ],
            main - y[:, :, :, 38],
            main - y[:, :, :, 37],
            main - y[:, :, :, 40],
            y[:, :, :, 41],
        ],
        3,
    ).mean((2, -1))


def bootstrap(u):
    y = u["path"][:, :, 0]
    old = u["loss"][:, :, 0, 0]
    new = u["loss"][:, :, 0, policy.MAIN]
    change = u["literal"][:, :, 0, policy.MAIN] - u["literal"][:, :, 0, 0]
    x = np.concatenate(
        [y, np.stack([old - new, u["empty"][:, :, 0, 0], change], 2)], axis=2
    )
    if x.shape != (2, 2, 42, 4, 2, 16) or not np.isfinite(x).all():
        raise ValueError("Expected paired paths")
    rng = np.random.default_rng(SEED)
    reps = []
    for _ in range(REPS // 100):
        w = np.zeros((100, 2, 16))
        for i in range(2):
            w[:, :, i::2] = rng.multinomial(8, np.full(8, 1 / 8), size=(100, 2))
        replicas = np.einsum("bgp,...gp->b...g", w, x) / 16
        reps.append(contrast(replicas))
    values = np.concatenate(reps)
    return {
        "center": contrast(x.mean(-1)[None])[0],
        "interval": np.quantile(values, [0.025, 0.975], axis=0),
        "se": values.std(0, ddof=1),
    }


def report():
    y = io.load(score.DEST, PINS[6648])
    r = bootstrap(y)
    for k, key in enumerate(["change", "reduction"]):
        np.testing.assert_allclose(
            r["center"][:, k], y[key][:, :, 0].mean((1, -1)), rtol=0, atol=1.0e-12
        )
    np.testing.assert_allclose(
        r["center"][:, 2],
        y["lead"][:, :, 0, :, :, 1].mean((1, -1)),
        rtol=0,
        atol=1.0e-12,
    )
    return {
        "run": 6650,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[6648]],
        "seed": SEED,
        "reps": REPS,
        "metrics": METRICS,
        "layout": "Model by metric by scenario. Positive favors the candidate. Conditional on templates, training and simulator, pair path weights within each population and starting parity. Select best comparator within seed and population for each replicate.",
    }, r


if __name__ == "__main__":
    io.save(DEST, *report())
