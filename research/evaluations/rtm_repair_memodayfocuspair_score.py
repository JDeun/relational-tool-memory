"""R9272. Measure independent source binding and question specificity on identical texts."""

import numpy as np
import rtm_repair_memodayfocuspair_data as d


def reliable(panel):
    e, c = panel["errors"], panel["check"]
    return (
        e.shape == (16, 2)
        and c.shape == (2, 2)
        and ((e >= 0) & (e <= 1e-4)).all()
        and ((c >= 0) & (c <= 1e-4)).all()
        and not c[:, 1].any()
    )


def grade(policy, labels, train, raw, seed=927201):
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
    joint = correct.reshape(3, 10, 2, 16, 2, 2, 4).all((2, 4)).sum((2, 3, 4))
    by = correct[0].reshape(10, 2, 16, 16).sum((1, 3))
    draw = np.random.default_rng(seed).integers(16, size=(4096, 16))
    ci = np.quantile((by[:1] - by)[:, draw].sum(-1), [0.025, 0.975], axis=-1).T
    g = raw["general"]
    scores = policy["scores"]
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
        and different[0, 0] >= 64
        and both[0, 0] >= 80
        and gain[1] >= 24
        and gain[2] >= 8
        and (ci[1:3, 0] > 0).all()
        and agree[0, 0] >= agree[0, 1] - 4
    )
    direct = (
        stable
        and (gain[list(d.DIRECT)] >= 8).all()
        and (ci[list(d.DIRECT), 0] > 0).all()
    )
    focused = stable and joint[0, 0] >= 64 and gain[5] >= 24 and ci[5, 0] > 0
    flags = {
        "stable": stable,
        "useful": useful,
        "direct": direct,
        "focused": focused,
        "candidate": useful and focused and direct,
    }
    return {
        "hits": hits,
        "agree": agree,
        "conflict": conflict,
        "both": both,
        "different": different,
        "joint": joint,
        "ci": ci,
        **{k: np.asarray(v) for k, v in flags.items()},
    }


def report():
    return {
        "run": 9272,
        "registration": d.REG,
        "sources": [d.PINS[n] for n in (9267, 9268, 9270, 9271)],
        "seed": 927201,
        "arms": d.ARMS,
        "layout": "Fixed clean targets for all three phases. Joint requires both institutions and questions correct, per language and edge. Context-level paired resampling.",
    }, grade(d.read(9271), d.labels(d.read(9267)["index"]), d.read(9268), d.read(9270))


if __name__ == "__main__":
    d.io.save(d.file(9272, "score"), *report())
