"""R9160. Score the signed query against its attention-only and full-block controls."""

import numpy as np
import rtm_repair_memodayquerysign_data as data


def grade(policy, labels, general):
    target = policy["direction"][0, :, :, None] * (2 * labels - 1) > 0
    pred = policy["pred"]
    correct = pred == target
    by = correct.reshape(3, 9, 2, 32, 8).sum((2, 4))
    hits = by.sum(-1)
    both = correct.all(2).sum((-1, -2))
    same = (pred[:, :, 0] == pred[:, :, 1]).sum((-1, -2))
    draw = np.random.default_rng(916005).integers(32, size=(4096, 32))
    differences = (by[:, :1] - by)[..., draw].sum(-1)
    ci = np.moveaxis(np.quantile(differences, [0.025, 0.975], axis=-1), 0, -1)
    stable = (
        general.shape == (24, 3)
        and not general[:, 0].any()
        and np.array_equal(general[:, 1], general[:, 2])
    )
    restored = np.array_equal(
        policy["scores"][0], policy["scores"][2]
    ) and np.array_equal(policy["direction"][0], policy["direction"][2])
    useful = (
        stable
        and restored
        and hits[0, 0] >= hits[0, 1] + 80
        and hits[0, 0] >= hits[0, 6] - 4
        and both[0, 0] >= 192
    )
    unique = (
        stable
        and restored
        and ((hits[0, 0] - hits[0, 1:8] >= 8) & (ci[0, 1:8, 0] > 0)).all()
    )
    return {
        "hits": hits,
        "both": both,
        "same": same,
        "ci": ci,
        "general": np.asarray(stable),
        "restored": np.asarray(restored),
        "useful": np.asarray(useful),
        "unique": np.asarray(unique),
        "different": np.asarray(np.count_nonzero(pred[0, 8] != pred[0, 5])),
    }


def report():
    return {
        "run": 9160,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9155, 9158, 9159)],
        "arms": data.ARMS,
        "seed": 916005,
        "layout": "Correct decisions and paired cases, paired intervals on internal minus each arm, disagreement between odd-only and direct attention, utility and unique gains.",
    }, grade(data.read(9159), data.labels(), data.read(9158)["general"])


if __name__ == "__main__":
    data.io.save(data.file(9160, "score"), *report())
