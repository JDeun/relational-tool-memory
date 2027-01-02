"""R6692. Paired path bootstrap and frozen screening decision for the new prior."""

import numpy as np
import rtm_repair_retrust_score as score

io = score.io
PINS = score.PINS
search = score.search
DEST = search.file(6692, "decision")
SEED = 669201
REPS = 10000
LABELS = (
    "changedBrier",
    "stableBrier",
    "onsetBrier",
    "repairBrier",
    "onsetLag",
    "repairLag",
    "qwenReward",
    "gemmaReward",
)


def contrast(obs):
    b = obs["brier"]
    w = obs["switch"]
    r = obs["reward"]
    if (
        b.shape != (4, 4, 2, 32)
        or w.shape != (4, 2, 2, 32, 4)
        or r.shape != (2, 6, 4, 2, 32)
        or not all(np.isfinite(a).all() for a in (b, w, r))
    ):
        raise ValueError("Unknown path layout")
    delta = b[1] - b[0]
    after = w[1] - w[0]
    return np.concatenate(
        [
            delta[1:].mean(0, keepdims=True),
            delta[:1],
            after[..., 0],
            after[..., 1],
            (r[:, 1, 1:] - r[:, 0, 1:]).mean(1),
        ],
        0,
    )


def decide(center, interval):
    if (
        center.shape != (8,)
        or interval.shape != (2, 8)
        or not np.isfinite(center).all()
        or not np.isfinite(interval).all()
        or (interval[0] > interval[1]).any()
    ):
        raise ValueError("Invalid intervals")
    return np.array(
        [
            center[0] <= -0.002,
            interval[1, 0] <= 0,
            center[1] <= 0.002,
            center[2] <= 0,
            center[3] <= 0,
            center[6] >= 0.001,
            center[7] >= 0.001,
        ]
    )


def report():
    x = io.load(score.DEST, PINS[6690])
    y = io.load(search.file(6691, "verify"), PINS[6691])
    if y["mismatch"].any() or (y["paid"] != 360).any():
        raise ValueError("Failed audit")
    result = contrast(x)
    rng = np.random.default_rng(SEED)
    w = np.zeros((REPS, 2, 32))
    for k in range(2):
        w[:, :, k::2] = rng.multinomial(16, np.full(16, 1 / 16), size=(REPS, 2))
    out = np.einsum("bgp,mgp->bm", w, result) / 64
    center = result.mean((1, 2))
    band = np.quantile(out, [0.025, 0.975], axis=0)
    passed = decide(center, band)
    return {
        "run": 6692,
        "registration": search.REG,
        "selection": score.predict.stream.SELECTION,
        "freeze": score.FREEZE,
        "sources": [PINS[6690], PINS[6691]],
        "seed": SEED,
        "replicates": REPS,
        "metrics": LABELS,
        "layout": "Candidate minus original differences. Jointly resample within group and initial focal source; share each path weight across the four worlds. Lower is better except reward. Gates in order are changed mean Brier and upper percentile, stable Brier, two early losses and both direct reward improvements. Upstream retention only.",
    }, {
        "path": result,
        "center": center,
        "interval": band,
        "pass": passed,
        "keep": np.asarray(passed.all()),
    }


if __name__ == "__main__":
    io.save(DEST, *report())
