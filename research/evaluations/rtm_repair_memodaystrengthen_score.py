"""R9101. Score stronger writes and check which reports were affected."""

import numpy as np
import rtm_repair_memodaystrengthen_data as data


def grade(raw, policy, labels):
    pred = policy["pred"]
    target = policy["direction"][0, :, :, None] * (2 * labels - 1) > 0
    correct = pred == target
    paired = correct.reshape(3, 8, 2, 32, 8).sum((2, 4))
    hits = paired.sum(-1)
    both = correct.all(2).sum((-1, -2))
    flips = (pred[:, :, 0] != pred[:, :, 1]).sum((-1, -2))
    delta = paired[:, 1:2] - paired
    ix = np.random.default_rng(910105).integers(32, size=(4096, 32))
    ci = np.moveaxis(
        np.quantile(delta[..., ix].sum(-1), [0.025, 0.975], axis=-1), 0, -1
    )
    weak = np.abs(raw["fb"][..., 0]) < 0.25
    counts = []
    for mask in (weak, ~weak):
        rows = []
        for j in (1, 2):
            p = pred[0, j]
            rows.append(
                [
                    mask.sum(),
                    (mask & (p[0] == p[1])).sum(),
                    (mask & (~correct[0, j].any(0))).sum(),
                    ((p != pred[0, 5]) & mask).sum(),
                ]
            )
        counts.append(rows)
    restored = np.array_equal(policy["scores"][0], policy["scores"][2])
    wins = (hits[0, 1] - hits[0] >= 8) & (ci[0, :, 0] > 0)
    return {
        "hits": hits,
        "both": both,
        "flipped": flips,
        "ci": ci,
        "bands": np.array(counts),
        "useful": np.asarray(
            both[0, 1] - both[0, 2] >= 8 and hits[0, 1] - hits[0, 2] >= -4 and restored
        ),
        "improved": np.asarray(wins[2]),
        "unique": np.asarray(wins[[0, 3, 4, 5, 6, 7]].all()),
    }


def report():
    return {
        "run": 9101,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9097, 9099, 9100)],
        "arms": data.ARMS,
        "seed": 910105,
        "layout": "Within weak and remaining signals, doubled then original, number of reports, same answer for tenants, both wrong, individual decisions unlike s f.",
    }, grade(data.read(9099), data.read(9100), data.labels())


if __name__ == "__main__":
    data.io.save(data.file(9101, "score"), *report())
