"""R9240. Evaluate the no-bypass candidate on an independent set of rules."""

import numpy as np
import rtm_repair_memodayonly_data as d
from rtm_repair_memodaygate_score import reliable


def grade(policy, labels, raw):
    signs = policy["direction"]
    target = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    mask = labels[..., 0] != labels[..., 1]
    pred = policy["pred"]
    correct = pred == target
    hits = correct.sum((2, 3, 4))
    agree = correct[..., ~mask].sum((2, 3))
    conflict = correct[..., mask].sum((2, 3))
    both = correct.all(2)[..., mask].sum(-1)
    different = (pred[:, :, 0] != pred[:, :, 1])[..., mask].sum(-1)
    per = correct[0].reshape(9, 2, 32, 8).sum((1, 3))
    draw = np.random.default_rng(924001).integers(32, size=(4096, 32))
    ci = np.quantile((per[:1] - per)[:, draw].sum(2), [0.025, 0.975], axis=-1).T
    scores = policy["scores"]
    g = raw["general"]
    stable = bool(
        "check" in raw
        and reliable(raw)
        and g.shape == (24, 3)
        and np.isfinite(g).all()
        and not g[:, 0].any()
        and np.array_equal(g[:, 1], g[:, 2])
        and np.array_equal(scores[0], scores[2])
    )
    gain = hits[0, 0] - hits[0]
    useful = (
        stable
        and both[0, 0] >= 80
        and different[0, 0] >= 64
        and gain[1] >= 24
        and gain[2] >= 8
        and (ci[1:3, 0] > 0).all()
        and agree[0, 0] >= agree[0, 1] - 4
    )
    direct = stable and (gain[3:5] >= 8).all() and (ci[3:5, 0] > 0).all()
    return {
        "hits": hits,
        "agree": agree,
        "conflict": conflict,
        "both": both,
        "different": different,
        "ci": ci,
        "stable": np.asarray(stable),
        "useful": np.asarray(useful),
        "direct": np.asarray(direct),
        "candidate": np.asarray(useful and direct),
    }


def report():
    return {
        "run": 9240,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9237, 9238, 9239)],
        "seed": 924001,
        "arms": d.ARMS,
        "layout": "Hits against clean truth with fixed signs, paired policy intervals, usefulness and direct advantages separately.",
    }, grade(d.read(9239), d.pairing()[1], d.read(9238))


if __name__ == "__main__":
    d.io.save(d.file(9240, "score"), *report())
