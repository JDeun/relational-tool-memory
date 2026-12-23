"""R9341. Separate recovery of a partition from useful predictions."""

import numpy as np
import rtm_repair_memodaylatentgroup_data as m
from rtm_repair_memodayprobehistory_score import resample


def evaluate(bank, policy, payoff):
    truth = bank["truth"][:, :, None]
    chosen = policy["sign"]
    fraction = (policy["group"] == bank["hidden"]).mean(1)
    accuracy = np.maximum(fraction, 1 - fraction)
    relation = (chosen == truth).sum(-1)
    hits = (
        payoff[
            :, :, np.arange(32) % 16, (chosen < 0).astype(int), (truth < 0).astype(int)
        ]
        .sum(-1)
        .transpose(2, 3, 4, 0, 1)
    )
    draws = np.random.default_rng(934101).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    delta, ci = resample(relation[:, :, 2, None] - relation[:, :, [1, 4]], freq)
    change, bounds = resample(hits[:, :, 2, :, 0] - hits[:, :, 1, :, 0], freq)
    margin, interval = resample(hits[:, :, 2, :, :1] - hits[:, :, 2, :, 1:], freq)
    limited = (
        (accuracy.mean() >= 0.9)
        & (delta[0, 0] >= 2)
        & (ci[0, 0, 0] > 0)
        & (ci[1:5, 0, 0] >= -1).all()
    )
    adopt = limited & (ci[5, 0, 0] >= -1)
    compress = (delta[0, 1] >= 1) & (ci[0, 1, 0] > 0)
    improve = (change[0] >= 8) & (bounds[0, :, 0] > 0) & (bounds[1:, :, 0] >= -8).all(0)
    internal = ((margin >= 8) & (interval[..., 0] > 0)).all((0, 2))
    return {
        "recovery": accuracy,
        "relation": relation,
        "hits": hits,
        "gain": delta,
        "ci": ci,
        "change": change,
        "bounds": bounds,
        "margin": margin,
        "interval": interval,
        "limited": np.asarray(limited),
        "adopt": np.asarray(adopt),
        "compress": np.asarray(compress),
        "improve": improve,
        "internal": internal,
    }


def report():
    return {
        "run": 9341,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9335, 9338, 9340)],
        "seed": 934101,
        "layout": "Learned versus institutional and uncentered correlation. Internal answer changes vs institutional. Within learned routing, internal versus six readers.",
    }, evaluate(m.read(9338), m.read(9340), m.previous.read(9335)["payoff"])


if __name__ == "__main__":
    m.io.save(m.file(9341, "score"), *report())
