"""R9197. Count changes on real conflicts and protect equal-answer cases."""

import numpy as np
import rtm_repair_memodaylater_data as d


def grade(policy, labels, raw):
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
    by = correct[0].reshape(9, 2, 32, 8).sum((1, 3))
    draw = np.random.default_rng(919705).integers(32, size=(4096, 32))
    ci = np.quantile((by[:1] - by)[:, draw].sum(-1), [0.025, 0.975], axis=-1).T
    idx = np.array([0, 1, 32, 33])
    tenant = (signs[0, 0, idx] < 0).astype(int)
    scores = policy["scores"]
    full = np.stack(
        [
            scores[0, 0, tenant, idx, 0],
            scores[0, 0, 1 - tenant, idx, 0],
            scores[0, 1, 0, idx, 0],
        ],
        axis=1,
    )
    split = policy["splitScores"]
    mismatch = np.count_nonzero((full > 0) != (split > 0))
    c = raw["cache"]
    g = raw["general"]
    stable = bool(
        mismatch == 0
        and c.shape == (4, 6)
        and np.all(c[:, 0] == 0)
        and np.all(c[:, 1:4] > 0)
        and np.all(c[:, 4:] <= 1e-4)
        and g.shape == (24, 3)
        and np.isfinite(g).all()
        and not g[:, 0].any()
        and np.array_equal(g[:, 1], g[:, 2])
        and np.array_equal(scores[0], scores[2])
        and all(np.all(raw[k] <= 1e-4) for k in ("errors", "check"))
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
    unique = useful and (gain[3:] >= 8).all() and (ci[3:, 0] > 0).all()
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
        "mismatch": np.asarray(mismatch),
        "splitMax": np.asarray(np.abs(full - split).max()),
    }


def report():
    return {
        "run": 9197,
        "registration": d.REG,
        "sources": [d.PINS[k] for k in (9192, 9195, 9196)],
        "arms": d.ARMS,
        "seed": 919705,
        "layout": "All actions use clean truth. Agreement and conflict each cover 256 decisions. Both and different count only 128 conflicts. Interval is internal minus each control.",
    }, grade(d.read(9196), d.labels(), d.read(9195))


if __name__ == "__main__":
    d.io.save(d.file(9197, "score"), *report())
