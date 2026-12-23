"""R9254. Check conflict benefits, agreement damage, recovery and external equivalence."""

import numpy as np
import rtm_repair_memodaycenterwrite_data as d


def grade(policy, labels, raw):
    signs = policy["direction"]
    truth = np.where(signs[0, ..., None] > 0, labels[..., 0], labels[..., 1])
    mask = labels[..., 0] != labels[..., 1]
    scores, pred = policy["scores"], policy["pred"]
    correct = pred == truth
    hits = correct.sum((2, 3, 4))
    agree = correct[..., ~mask].sum((2, 3))
    conflict = correct[..., mask].sum((2, 3))
    bothMask = correct.all(2) & mask
    both = bothMask.sum((2, 3))
    different = (pred[:, :, 0] != pred[:, :, 1])[..., mask].sum(-1)
    by = correct[0].reshape(10, 2, 32, 8).sum((1, 3))
    paired = bothMask[0].reshape(10, 32, 8).sum(-1)
    ids = np.random.default_rng(925401).integers(32, size=(4096, 32))
    ci = np.quantile((by[:1] - by)[:, ids].sum(2), [0.025, 0.975], axis=-1).T
    pair_ci = np.quantile((paired[0] - paired[5])[ids].sum(1), [0.025, 0.975])
    error, check, g = raw["errors"], raw["check"], raw["general"]
    stable = bool(
        error.shape == (32, 4)
        and check.shape == (2, 2)
        and g.shape == (24, 3)
        and np.isfinite(g).all()
        and (g[:, 0] == 0).all()
        and np.array_equal(g[:, 1], g[:, 2])
        and ((check >= 0) & (check <= 1e-4)).all()
        and not check[:, 1].any()
        and ((error >= 0) & (error <= 1e-4)).all()
        and np.array_equal(scores[0], scores[2])
        and np.abs(scores[:, 0] - scores[:, 9]).max() <= 1e-4
        and np.array_equal(pred[:, 0], pred[:, 9])
    )
    gain = hits[0, 0] - hits[0]
    useful = (
        stable
        and both[0, 0] >= 80
        and different[0, 0] >= 64
        and agree[0, 0] >= agree[0, 1] - 4
        and gain[1] >= 24
        and gain[2] >= 8
        and (ci[1:3, 0] > 0).all()
    )
    direct_arms = [3, 4, 6, 7]
    direct = (
        stable and (gain[direct_arms] >= 8).all() and (ci[direct_arms, 0] > 0).all()
    )
    improved = (
        stable
        and both[0, 0] - both[0, 5] >= 8
        and pair_ci[0] > 0
        and agree[0, 0] >= agree[0, 5] - 4
        and gain[5] >= 0
    )
    return {
        "hits": hits,
        "agree": agree,
        "conflict": conflict,
        "both": both,
        "different": different,
        "ci": ci,
        "pairCI": pair_ci,
        "stable": np.asarray(stable),
        "useful": np.asarray(useful),
        "direct": np.asarray(direct),
        "improved": np.asarray(improved),
        "candidate": np.asarray(useful and improved and direct),
    }


def report():
    return {
        "run": 9254,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9251, 9252, 9253)],
        "arms": d.ARMS,
        "seed": 925401,
        "layout": "Action and pair outcomes under fixed clean targets. Policy-level paired intervals on total differences and on both-correct conflict pairs vs the original gate.",
    }, grade(d.read(9253), d.pairing()[1], d.read(9252))


if __name__ == "__main__":
    d.io.save(d.file(9254, "score"), *report())
