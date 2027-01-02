"""R9068. Test selective reuse when a report's original evidence disappears."""

import numpy as np
import rtm_repair_memodayanchorvote_data as data


def grade(plan, raw, pol, target):
    displaced = plan["address"][1] != np.arange(64)
    active = raw["chosen"] >= 0
    exact = raw["chosen"] == np.arange(64)[:, None]
    masks = np.stack((exact, active & ~exact, ~active), axis=2)
    counts = np.stack(
        [masks[..., mask, :].sum((-1, -2)) for mask in (displaced, ~displaced)], axis=2
    )
    pred = pol["pred"]
    correct = pred == target
    hits = correct.sum((-1, -2))
    grouped = correct.reshape(4, 8, 32, 8).sum(-1)[..., plan["groups"]].sum(-1)
    gain = grouped[:, 1:2] - grouped
    idx = np.random.default_rng(906805).integers(16, size=(4096, 16))
    ci = np.moveaxis(
        np.quantile(gain[..., idx].sum(-1), [0.025, 0.975], axis=-1), 0, -1
    )
    wins = (gain.sum(-1) >= 4) & (ci[..., 0] > 0)
    swap = counts[1, 0, 0] - counts[1, 1, 0]
    missing = counts[2, 0, 0] - counts[2, 1, 0]
    restored = np.array_equal(pol["scores"][0], pol["scores"][-1])
    return {
        "hits": hits,
        "counts": counts,
        "ci": ci,
        "changed": (pred != pred[0]).sum((-1, -2)),
        "onDisplaced": correct[..., displaced, :].sum((-1, -2)),
        "byLanguage": correct.reshape(4, 8, 32, 2, 4).sum((-1, -3)),
        "retrieval": np.asarray(
            restored
            and swap[0] >= 16
            and swap[1] <= -16
            and missing[1] <= -32
            and hits[0, 1] >= hits[0, 4] - 4
        ),
        "absolute": np.asarray(counts[2, 0, 0, 1] <= 16),
        "unique": np.asarray(wins[:3, [0, 2, 3, 5, 6, 7]].all()),
        "preserved": np.asarray(pol["generalKL"] <= 0.02 and pol["topChanges"] <= 1),
    }


def report():
    return {
        "run": 9068,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in range(9064, 9068)],
        "arms": data.ARMS,
        "seed": 906805,
        "layout": "Retrieval counts by phase, selector, affected or intact, correct or wrong or skipped. Intervals for paired differences against new internal scores with all reports and translations kept together.",
    }, grade(*(data.read(n) for n in range(9065, 9068)), data.labels())


if __name__ == "__main__":
    data.io.save(data.file(9068, "score"), *report())
