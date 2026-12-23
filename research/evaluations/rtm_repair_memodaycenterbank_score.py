"""R9035. Paired bilingual bootstrap and frozen acceptance rules."""

import numpy as np
import rtm_repair_memodaycenterbank_data as data


def interval(per_cluster):
    n = per_cluster.shape[-1]
    ix = np.random.default_rng(903505).integers(n, size=(4096, n))
    return np.moveaxis(
        np.quantile(per_cluster[..., ix].sum(-1), [0.025, 0.975], axis=-1), 0, -1
    )


def group_difference(pred, target):
    if pred.shape != (3, 6, 64, 4) or target.shape != (64, 4):
        raise ValueError("Expected responses by phase, arm, language and report")
    totals = (pred == target).reshape(3, 6, 32, 8).sum(-1)
    return totals, totals[:, 1:2] - totals


def summarize(pred, target):
    counts, gains = group_difference(pred, target)
    hits = counts.sum(-1)
    delta = gains.sum(-1)
    ci = interval(gains)
    wins = (delta >= 4) & (ci[:, :, 0] > 0)
    flips = (pred != pred[0]).sum((2, 3))
    return {
        "hits": hits,
        "delta": delta,
        "ci": ci,
        "flips": flips,
        "unique": np.asarray(wins[:2, [0, 2, 3]].all()),
        "robust": np.asarray(
            wins[1, 4] and hits[1, 1] >= hits[0, 1] - 4 and not flips[2].any()
        ),
    }


def report():
    return {
        "run": 9035,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9031, 9034)],
        "seed": 903505,
        "arms": data.ARMS,
        "layout": "Three assignments by six choices. Paired 95 percent intervals cluster all reports and both languages by question. Both placement gates compare to the internal gated path.",
    }, summarize(data.read(9034)["pred"], data.labels())


if __name__ == "__main__":
    data.io.save(data.file(9035, "score"), *report())
