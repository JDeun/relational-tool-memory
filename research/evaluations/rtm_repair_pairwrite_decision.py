"""R6850. Population of paired handovers, with control selection inside each draw."""

import numpy as np
import rtm_repair_pairwrite_data as src

io, PINS, REG = src.io, src.PINS, src.REG
DEST = src.file(6850, "decision")
SEED = 684402


def evaluate(score):
    pairs = score["pairs"]
    if pairs.shape != (6, 2, 2, 2) or not np.array_equal(
        np.sort(pairs.ravel()), np.arange(48)
    ):
        raise ValueError("Wrong pairing")
    hit, brier = score["hit"], score["brier"]
    if (
        hit.shape != (2, 6, 48)
        or not np.isin(hit, (0, 0.5, 1)).all()
        or brier.shape != hit.shape
        or not np.isfinite(brier).all()
        or brier.min() < 0
        or brier.max() > 1
    ):
        raise ValueError("Invalid metrics")
    ids = pairs.transpose(1, 0, 2, 3).reshape(2, 12, 2)
    paired = hit[:, :, ids].mean(-1)
    bylang = paired.mean(-1)
    rate = bylang.mean(-1)
    loss = brier.mean(-1)
    delta = paired[:, :1] - paired[:, 1:]
    freq = np.random.default_rng(SEED).multinomial(
        12, np.full(12, 1 / 12), size=(10000, 2)
    )
    boot = (freq.reshape(-1, 24) @ delta.reshape(-1, 24).T / 24).reshape(-1, 2, 5)
    interval = np.quantile(boot.min(-1), [0.025, 0.975], axis=0)
    gap = rate[:, 0] - rate[:, 1:].max(-1)
    guard = bylang[:, 0] - bylang[:, 1:].max(1)
    lossGap = loss[:, 0] - loss[:, 1:].min(-1)
    passed = (
        (gap >= 0.05 - 1e-12)
        & (interval[0] > 0)
        & (lossGap <= 1e-12)
        & (guard >= -0.05 - 1e-12).all(-1)
    )
    count = (hit[:, 0] != hit[:, 1]).sum(-1)
    return {
        "rate": rate,
        "hits": hit.sum(-1),
        "languageRate": bylang,
        "brier": loss,
        "gap": gap,
        "guard": guard,
        "lossGap": lossGap,
        "interval": interval,
        "best": 1 + rate[:, 1:].argmax(-1),
        "disagreement": count,
        "predictions": np.stack([rate[:, 0] > 0.5, count <= 4], axis=1),
        "modelPass": passed,
        "screen": np.asarray(passed.all()),
    }


def report():
    verify = io.load(src.file(6849, "verify"), PINS[6849])
    if (
        not verify["passed"]
        or verify["maxOrdinaryError"] > 0.002
        or verify["maxError"] > 1e-10
    ):
        raise ValueError("Verification failed")
    return {
        "run": 6850,
        "registration": REG,
        "sources": [PINS[n] for n in (6848, 6849)],
        "seed": SEED,
        "models": src.MODELS,
        "readers": src.READERS,
        "layout": "Hit rate, Brier loss and margins over the best of five controls. Paired by opposite priority and stratified by language with 10000 replicates. Control reselected in each replicate.",
    }, evaluate(io.load(src.file(6848, "score"), PINS[6848]))


if __name__ == "__main__":
    io.save(DEST, *report())
