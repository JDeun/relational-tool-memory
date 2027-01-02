"""R9346. Compare choosing an explanation with committing to either in advance."""

import numpy as np
import rtm_repair_memodaycompete_data as m
from rtm_repair_memodayprobehistory_score import resample


def assess(values, freq, minimum, loss):
    # Values are stream by phase by world by policy, optionally followed by model.
    diff = values[:, :, :, 6, None] - values[:, :, :, [1, 2, 4]]
    gain, bounds = resample(diff, freq)
    low = bounds[..., 0]
    keep = (
        (gain[:, 0, 0] >= minimum)
        & (gain[:, 5, 1] >= minimum)
        & (low[:, 0, 0] > 0)
        & (low[:, 5, 1] > 0)
        & (low[:, :, :2] >= -loss).all((1, 2))
    )
    return gain, bounds, keep


def grade(bank, policy, payoff):
    selected = policy["sign"]
    correct = bank["truth"][:, None, :, None]
    relation = (selected == correct).sum(-1)
    hits = (
        payoff[
            :,
            :,
            np.arange(32) % 16,
            (selected < 0).astype(int),
            (correct < 0).astype(int),
        ]
        .sum(-1)
        .transpose(2, 3, 4, 5, 0, 1)
    )
    restored = np.asarray(
        np.array_equal(selected[:, 0], selected[:, 2])
        and np.array_equal(policy["prefer"][:, 0], policy["prefer"][:, 2])
    )
    draws = np.random.default_rng(934601).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    gain, ci, adopt = assess(relation, freq, 2, 1)
    change, bounds, improve = assess(hits[..., 0], freq, 8, 8)
    main = hits[:, 0, :, 6]
    margin, interval = resample(main[..., :1] - main[..., 1:], freq)
    internal = ((margin >= 8) & (interval[..., 0] > 0)).all((0, 2))
    return {
        "relation": relation,
        "hits": hits,
        "gain": gain,
        "ci": ci,
        "change": change,
        "bounds": bounds,
        "margin": margin,
        "interval": interval,
        "restored": restored,
        "adopt": adopt & restored,
        "improve": improve & adopt[:, None] & restored,
        "internal": internal,
    }


def report():
    return {
        "run": 9346,
        "registration": m.REG,
        "sources": [m.PINS[n] for n in (9335, 9343, 9345)],
        "seed": 934601,
        "layout": "Competing minus institutional, learned and uncentered matching, separately by clean, damaged and restored. Internal margin over six controls on clean data.",
    }, grade(m.read(9343), m.read(9345), m.latent.previous.read(9335)["payoff"])


if __name__ == "__main__":
    m.io.save(m.file(9346, "score"), *report())
