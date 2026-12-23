"""R9005. Locate lost answers and separate calibration from hard decisions."""

import numpy as np
import rtm_repair_memodayvetopeer_data as data


def summarize(lock, source):
    p = lock["prob"]
    asked = lock["asked"][None, :, None, :]
    if (
        p.shape != (3, 512, 7, 64)
        or source.shape != (3, 512, 64)
        or not np.isin(source, [0, 1]).all()
        or not np.isfinite(p).all()
        or not ((p >= 0) & (p <= 1)).all()
    ):
        raise ValueError("Invalid probability panel")
    if (
        asked.shape != (1, 512, 1, 64)
        or asked.dtype.kind != "b"
        or (asked.sum(-1) != 24).any()
    ):
        raise ValueError("Invalid probe mask")
    choice = p > 0.5 + 1e-12
    truth = source[:, :, None, :]
    correct = choice == truth
    totals = correct.sum(-1)
    seen = (correct & asked).sum(-1)
    if (seen[:, :, 2] != 18).any():
        raise ValueError("Expected exactly six probe errors")
    same = ((choice[:, :, 2] == choice[:, :, 0]) | asked[:, :, 0]).all()
    diff = totals - totals[:, :, :1]
    draws = np.random.default_rng(900304).integers(512, size=(4096, 512))
    weights = np.zeros_like(draws)
    np.add.at(weights, (np.arange(4096)[:, None], draws), 1)
    samples = diff.swapaxes(1, 2).astype(float) @ weights.T / 512
    ci = np.moveaxis(np.quantile(samples, [0.025, 0.975], axis=-1), 0, -1)
    delta = diff.mean(1)
    brier = ((p - truth) ** 2).mean((1, 3))
    passed = same and (delta[1:, 2] >= 1).all() and (ci[1:, 2, 0] > 0).all()
    return {
        "hits": totals.mean(1),
        "observedHits": seen.mean(1),
        "otherHits": (totals - seen).mean(1),
        "brier": brier,
        "delta": delta,
        "ci": ci,
        "harm": brier > brier[:, 1:2],
        "passed": np.array(passed),
        "adopt": np.array(passed and delta[0, 2] > -1),
    }


def report():
    return {
        "run": 9005,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9003, 9004)],
        "seed": 900304,
        "arms": data.ARMS,
        "layout": "Source hits per 64, separately for 24 observed and 40 others. Deltas against original. Harm compares probability error with peer removal.",
    }, summarize(data.read(9004), data.labels(data.read(9003)["seeds"]))


if __name__ == "__main__":
    data.io.save(data.file(9005, "score"), *report())
