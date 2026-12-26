"""R9001. Score transfer of learned history reliability and its calibration cost."""

import numpy as np
import rtm_repair_memodaypriority_data as data

SEED = 899807
LEARNED = 1
THRESHOLD = 0.5 + 1e-12


def _prob(lock, key, shape):
    x = lock[key]
    if (
        x.shape != shape
        or x.dtype != np.float64
        or not np.isfinite(x).all()
        or (x < 0).any()
        or (x > 1).any()
    ):
        raise ValueError(f"Expected complete float64 probabilities for {key}")
    return x


def summarize(lock, source):
    shape = (3, 256, 64)
    if (
        source.shape != shape
        or source.dtype.kind not in "iu"
        or not np.isin(source, (0, 1)).all()
    ):
        raise ValueError("Expected binary sources for all three reliability settings")
    prob = _prob(lock, "prob", (3, 256, 5, 64))
    progress = _prob(lock, "progress", (4, *shape))
    counter = _prob(lock, "counter", shape)
    target = source[:, :, None, :]
    choice = prob > THRESHOLD
    hits = (choice == target).sum(-1)
    brier = np.square(prob - target).mean((1, 3))
    net = hits[:, :, LEARNED, None] - hits
    delta = net.mean(1)

    # Share draws across conditions and controls, keeping all 64 policies together.
    draws = np.random.default_rng(SEED).integers(256, size=(4096, 256))
    weights = np.zeros_like(draws)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    samples = net.transpose(0, 2, 1) @ weights.T / 256
    ci = np.moveaxis(np.quantile(samples, (0.025, 0.975), axis=-1), 0, -1)
    beats = (delta >= 1) & (ci[..., 0] > 0)
    passed = beats[:, [0, 2]].all(1)
    calibrated = brier[:, LEARNED, None] < brier[:, 3:5]
    return {
        "meanHits": hits.mean(1),
        "brier": brier,
        "delta": delta,
        "ci": ci,
        "progressHits": ((progress > THRESHOLD) == source).sum(-1).mean(2),
        "changed": ((counter > THRESHOLD) != choice[:, :, LEARNED]).sum((1, 2)),
        "passed": passed,
        "strong": passed & (beats[:, 3:5] & calibrated).all(1),
        "harm": brier[:, LEARNED] > brier[:, 0],
    }


def report():
    seeds = data.read(8998)["seeds"]
    lock = data.read(9000)
    return {
        "run": 9001,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8998, 9000)],
        "seed": SEED,
        "arms": data.ARMS,
        "layout": (
            "Reliability 0.9, 0.7, 0.5 by method. Paired differences in correct "
            "sources per world subtract each method from learned. Progress gives "
            "mean hits after zero through three checks per group. Changed counts "
            "all decisions flipped by reversing the first check in each group. "
            "Harm compares learned Brier loss with the relation removed."
        ),
    }, summarize(lock, data.labels(seeds))


if __name__ == "__main__":
    data.io.save(data.file(9001, "score"), *report())
