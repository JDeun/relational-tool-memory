"""R6631. Paired path uncertainty conditional on the questions and policy."""

import numpy as np
import rtm_repair_span_protect as protect
import rtm_repair_span_score as score

data = score.data
policy = score.policy
io = score.io
PINS = score.PINS
SEED = 663101
DEST = data.file(6631, "paths")
METRICS = ("off", "bestDirect", "bestFixed", "on", "irrelevantLoss", "lossReduction")
REPS = 10000


def metrics(x, y):
    # Replicate, model, seed, reader, condition, population.
    candidate = x[:, :, :, 0]
    return np.stack(
        [
            candidate - x[:, :, :, 1],
            *[candidate - x[:, :, :, k].max(3) for k in (policy.EXT, policy.MATCH)],
            candidate - y[:, :, :, 0],
            y[:, :, :, 1],
            y[:, :, :, 2] - y[:, :, :, 1],
        ],
        3,
    ).mean((2, -1))


def bootstrap(path, loss):
    x = path[:, :, 0]
    y = np.stack((path[:, :, 6, 0], loss[:, :, 0, 0], loss[:, :, 6, 0]), 2)
    if x.shape != (2, 2, 35, 4, 2, 16) or y.shape != (2, 2, 3, 4, 2, 16):
        raise ValueError("Unexpected path axes")
    rng = np.random.default_rng(SEED)

    def draw(v, w):
        return np.einsum("bgp,...gp->b...g", w, v) / 16

    samples = []
    for _ in range(REPS // 100):
        w = np.zeros((100, 2, 16))
        for i in (0, 1):
            w[:, :, i::2] = rng.multinomial(8, np.full(8, 1 / 8), size=(100, 2))
        samples.append(metrics(draw(x, w), draw(y, w)))
    sample = np.concatenate(samples)
    return {
        "center": metrics(x.mean(-1)[None], y.mean(-1)[None])[0],
        "interval": np.quantile(sample, [0.025, 0.975], axis=0),
        "se": sample.std(0, ddof=1),
    }


def report():
    action = io.load(score.DEST, PINS[6628])
    harm = io.load(protect.DEST, PINS[6629])
    result = bootstrap(action["path"], harm["loss"])
    np.testing.assert_allclose(
        result["center"][:, :3],
        action["gap"][:, :, 0].mean((1, 3)).swapaxes(1, 2),
        atol=1e-12,
        rtol=0,
    )
    return {
        "run": 6631,
        "registration": data.REG,
        "freeze": score.FREEZE,
        "sources": [PINS[6628], PINS[6629]],
        "metrics": METRICS,
        "seed": SEED,
        "reps": REPS,
        "layout": "Point and pointwise intervals by model, metric, scenario. Reselect controls per replicate, seed and population. Preserve start parity in each population and pair paths across systems. First four metrics are differences in action reward. Last two give the rate of previously correct literal answers lost and its reduction from always on.",
    }, result


if __name__ == "__main__":
    io.save(DEST, *report())
