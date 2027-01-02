"""R9265. Separate agreement costs from conflict benefits and label-informed ceilings."""

import numpy as np
import rtm_repair_memodaypairselect_fit as d
from rtm_repair_memodaypairselect_policy import select


def grade(policy, base):
    truth = base["truth"]
    mask = truth[:, 0] != truth[:, 1]
    chosen = policy["score"] > 0
    tp = (chosen & mask[:, None]).sum((-2, -1))
    fp = (chosen & ~mask[:, None]).sum((-2, -1))
    pred = policy["pred"]
    np.testing.assert_array_equal(pred[:, 0], pred[:, 2])
    correct = pred == truth[:, None, None, None]
    hits = correct.sum((-3, -2, -1))
    clean = correct[:, 0]
    agree = (clean & ~mask[:, None, None, None]).sum((-3, -2, -1))
    conflict = hits[:, 0] - agree
    pairs = clean.all(3) & mask[:, None, None]
    both = pairs.sum((-2, -1))
    oracle = np.empty((3, 3, 4), np.int64)
    for i, j in np.ndindex(3, 3):
        right = select(base["values"][i, j], mask[i]) == truth[i]
        oracle[i, j] = [
            right.sum(),
            right[:, ~mask[i]].sum(),
            right[:, mask[i]].sum(),
            right[:, mask[i]].all(0).sum(),
        ]
    # Each policy retains all eight bilingual pairs and both institutions.
    counts = clean.reshape(3, 3, 5, 2, 32, 8).sum((3, 5))
    by_both = pairs.reshape(3, 3, 5, 32, 8).sum(4)
    main = counts[:, 0, 0]
    delta = np.stack(
        [
            by_both[:, 0, 0] - by_both[:, 0, 2],
            main - counts[:, 0, 2],
            main - counts[:, 1, 1],
            main - counts[:, 2, 1],
        ],
        axis=-1,
    )
    draw = np.random.default_rng(926501).integers(32, size=(4096, 3, 32))
    samples = delta[np.arange(3)[None, :, None], draw].sum(2).mean(1)
    ci = np.quantile(samples, [0.025, 0.975], axis=0).T
    effect = delta.sum(1).mean(0)
    improved = (
        (both[:, 0, 0] - both[:, 0, 2] >= 8).all()
        and (agree[:, 0, 0] >= agree[:, 0, 2] - 4).all()
        and (delta[:, :, 1].sum(1) >= 0).all()
        and ci[0, 0] > 0
    )
    candidate = (
        improved
        and (both[:, 0, 0] >= 80).all()
        and (delta[:, :, 2:].sum(1) >= 8).all()
        and (ci[2:, 0] > 0).all()
    )
    return {
        "hits": hits,
        "agree": agree,
        "conflict": conflict,
        "both": both,
        "tp": tp,
        "fp": fp,
        "oracle": oracle,
        "effect": effect,
        "ci": ci,
        "improved": np.asarray(improved),
        "candidate": np.asarray(candidate),
    }


def report():
    return {
        "run": 9265,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9260, 9264)],
        "arms": d.limit.ARMS,
        "modes": d.MODES,
        "seed": 926501,
        "layout": "Clean and damaged hits, clean agreement and conflict counts, true and false disagreement calls per 128, label-aware diagnostic. Stratified gain intervals over all three existing panels.",
    }, grade(d.read(9264), d.limit.read(9260))


if __name__ == "__main__":
    d.io.save(d.file(9265, "score"), *report())
