"""R9204. Grade signed readouts and the actual decision value of an extra observation."""

import numpy as np
import rtm_repair_memodaycontrastread_fit as f


def site_counts(pred, truth):
    def count(values):
        return (values == truth).reshape(7, 2, 32, 8).sum((1, 3))

    known = count(pred)
    swapped = count(pred[:, ::-1])
    limit = 2 * (pred[:, 0] != pred[:, 1]).reshape(7, 32, 8).sum(-1)
    if np.any(np.abs(known - swapped) > limit):
        raise ValueError("Two responses per differing pair is an absolute bound")
    return known, swapped, limit


def replay(raw, known, swapped):
    weights = raw["weight"].astype(float) / 2
    if weights.shape != (64, 32) or np.any(weights.sum(1) != 32):
        raise ValueError("Invalid policy weights")
    actions = raw["decision"][:, :, :, [0, 2, 4], :]
    change = raw["change"]
    if actions.shape != (64, 4, 64, 3, 32) or change.shape != (64, 4, 64, 32):
        raise ValueError("Unexpected history shape")
    wrong = np.concatenate(
        (change[..., None, :], actions != change[..., None, :]), axis=-2
    )
    rates = wrong.mean(2)
    expected = (weights @ known.T)[:, None, None, :] + (
        weights[:, None, None, :] * rates
    ) @ (swapped - known).T
    primary = expected[:, :3].mean(1)
    delta = primary[:, 2] - primary[:, 1]
    draw = np.random.default_rng(920402).integers(64, size=(4096, 64))
    ci = np.quantile(delta[draw].mean(1), [0.025, 0.975], axis=0).T
    return {
        "primary": primary.mean(0).T,
        "exceptions": expected[:, 3].mean(0).T,
        "probeCI": ci,
        "probe": (delta.mean(0) >= 1) & (ci[:, 0] > 0),
    }


def grade(policy, labels, raw):
    truth = np.where(
        policy["direction"][0, ..., None] > 0, labels[..., 0], labels[..., 1]
    )
    pred = policy["pred"]
    correct = pred == truth
    conflict = labels[..., 0] != labels[..., 1]
    hits = correct.sum((2, 3, 4))
    agree = correct[0][..., ~conflict].sum((1, 2))
    both = correct[0].all(1)[:, conflict].sum(1)
    different = (pred[0, :, 0] != pred[0, :, 1])[:, conflict].sum(1)
    known, swapped, limit = site_counts(pred[0], truth)
    np.testing.assert_array_equal(known.sum(1), hits[0])
    draws = np.random.default_rng(920401).integers(32, size=(4096, 32))
    ci = np.quantile((known[:1] - known)[:, draws].sum(2), [0.025, 0.975], axis=1).T
    gain = hits[0, 0] - hits[0]
    ref = [3, 4]
    direct = [2, 5, 6]
    useful = (
        both[0] >= 80
        and different[0] >= 64
        and (gain[ref] >= 24).all()
        and (ci[ref, 0] > 0).all()
        and (agree[0] >= agree[ref] - 4).all()
    )
    unique = useful and (gain[direct] >= 8).all() and (ci[direct, 0] > 0).all()
    return {
        "hits": hits,
        "agree": agree,
        "both": both,
        "different": different,
        "ci": ci,
        "useful": np.asarray(useful),
        "unique": np.asarray(unique),
        "known": known,
        "swapped": swapped,
        "limit": limit,
        **replay(raw, known, swapped),
    }


def report():
    return {
        "run": 9204,
        "registration": f.REG,
        "sources": [f.d.PINS[n] for n in (9189, 9192, 9203)],
        "arms": f.ARMS,
        "seeds": [920401, 920402],
        "layout": "Clean truth retained across corruption. Counts of clean, reversed and at most affected responses per policy. Weighted hits per 512 for reuse, stop, ninth bundled, targeted. Last three contrasts rely on recorded observations, not live latency.",
    }, grade(f.read(9203), f.d.labels(), f.b.read(9189))


if __name__ == "__main__":
    f.io.save(f.file(9204, "score"), *report())
