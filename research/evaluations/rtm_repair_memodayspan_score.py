"""R9211. Decision transfer and comparison to matched, early and late controls."""

import numpy as np
import rtm_repair_memodayspan_data as d


def reliable(panel):
    err, check = panel["errors"], panel["check"]
    return (
        err.shape == (32,)
        and check.shape == (2, 2)
        and np.all((err >= 0) & (err <= 1e-4))
        and np.all((check >= 0) & (check <= 1e-4))
        and not check[:, 1].any()
    )


def grade(policy, labels, train, raw):
    signs = policy["direction"]
    truth = np.where(signs[0, :, :, None] > 0, labels[..., 0], labels[..., 1])
    mask = labels[..., 0] != labels[..., 1]
    pred = policy["pred"]
    correct = pred == truth
    hits = correct.sum((2, 3, 4))
    agree = correct[..., ~mask].sum((2, 3))
    conflict = correct[..., mask].sum((2, 3))
    both = correct.all(2)[..., mask].sum(-1)
    different = (pred[:, :, 0] != pred[:, :, 1])[..., mask].sum(-1)
    by = correct[0].reshape(8, 2, 32, 8).sum((1, 3))
    draw = np.random.default_rng(921101).integers(32, size=(4096, 32))
    ci = np.quantile((by[:1] - by)[:, draw].sum(-1), [0.025, 0.975], axis=-1).T
    scores = policy["scores"]
    g = raw["general"]
    stable = bool(
        reliable(train)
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
        and ci[1, 0] > 0
        and agree[0, 0] >= agree[0, 1] - 4
    )
    unique = useful and (gain[2:] >= 8).all() and (ci[2:, 0] > 0).all()
    return {
        "hits": hits,
        "agree": agree,
        "conflict": conflict,
        "both": both,
        "different": different,
        "ci": ci,
        "stable": np.asarray(stable),
        "useful": np.asarray(useful),
        "unique": np.asarray(unique),
    }


def report():
    return {
        "run": 9211,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9206, 9207, 9209, 9210)],
        "arms": d.ARMS,
        "seed": 921101,
        "layout": "Correct actions using original source choices at all phases. Both and different apply to conflicts only. Internal minus controls on 32 paired policies.",
    }, grade(d.read(9210), d.pairing()[1], d.read(9207), d.read(9209))


if __name__ == "__main__":
    d.io.save(d.file(9211, "score"), *report())
