"""R9358. Grade targeted repeats against new sites and random repeats."""

import numpy as np
import rtm_repair_memodayuniquereply_data as m
from rtm_repair_memodayprobeagain_score import gains
from rtm_repair_memodayprobehistory_score import resample


def score(bank, raw, payoff):
    sign = raw["sign"]
    truth = bank["truth"][:, :, None, None]
    relation = (sign == truth).sum(-1)
    hits = (
        payoff[
            :, :, np.arange(32) % 16, (sign < 0).astype(int), (truth < 0).astype(int)
        ]
        .sum(-1)
        .transpose(2, 3, 4, 5, 0, 1)
    )
    draws = np.random.default_rng(935801).integers(128, size=(4096, 128))
    freq = np.stack([np.bincount(row, minlength=128) for row in draws])
    gain, ci, change, bounds, adopt = gains(relation, freq, 0.25, 0.5)
    result, interval, answer, answer_bounds, improve = gains(hits[..., 0], freq, 1, 3)
    versus = relation[..., 2] - relation[..., 3]
    old, old_ci = resample(
        np.stack([versus[:, [0, 5], 1].mean(1), versus[:, [1, 2], 0].mean(1)], axis=-1),
        freq,
    )
    replace = np.asarray(
        adopt and old_ci[0, 0] >= -0.25 and old[1] >= 0.15 and old_ci[1, 0] > 0
    )
    damaged = raw["order"][np.arange(128), raw["damage"]]
    again = raw["last"] != raw["order"][:, None, None, None, 7]
    found = (
        again
        & (raw["last"] == damaged[:, None, None, None])
        & (np.arange(3)[None, None, :, None] != 0)
    )
    return {
        "old": old,
        "oldCI": old_ci,
        "replace": replace,
        "hits": hits,
        "relation": relation,
        "gain": gain,
        "ci": ci,
        "change": change,
        "bounds": bounds,
        "adopt": adopt,
        "result": result,
        "interval": interval,
        "answer": answer,
        "answerBounds": answer_bounds,
        "improve": improve,
        "repeated": again.sum(0),
        "found": found.sum(0),
        "meanUs": raw["wall"].mean((0, 1, 2)) / 1e3,
        "p95Us": np.quantile(raw["wall"], 0.95, axis=(0, 1, 2)) / 1e3,
        "cpuUs": raw["cpu"].mean((0, 1, 2)) / 1e3,
    }


def report():
    return {
        "run": 9358,
        "registration": m.REG,
        "sources": [m.PINS[k] for k in (9335, 9356, 9357)],
        "seed": 935801,
        "layout": "Unique suspect repeat minus next location and conditional random repeat. Primary paired average is across persistent-group and institutional changes in the one-shot fault channel.",
    }, score(m.read(9356), m.read(9357), m.latent.previous.read(9335)["payoff"])


if __name__ == "__main__":
    m.io.save(m.file(9358, "score"), *report())
