"""Choose pooled or conditional priors from independent devices sharing an evaluation population."""

import json

import numpy as np
from rtm_repair_memodaydory_elmhavenjay import (
    agent,
    candidates,
    columns,
    mixture,
    predict,
    src,
    u,
)

SEEDS = range(225901001, 225901005)


def score(x, y, idx, left, observed, suspect, policy):
    keep = y[idx] != 0
    error = observed[keep] != y[idx][keep]
    old, _ = predict(x[idx][keep], error, x[left])
    raw, ids = candidates(x[suspect])
    full = columns(x)
    np.testing.assert_array_equal(full[suspect], raw)
    vals = []
    for keys in (ids, np.arange(41), ids[ids < 21]):
        pr, _ = mixture(full[idx[keep]][:, keys], error, full[left][:, keys], 0.8)
        vals.append(pr)
    band = int(error.sum() > 2)
    choose = bool(policy[band])
    return np.stack(
        [
            vals[0] if choose else old[2],
            vals[0],
            vals[1],
            old[0],
            vals[2],
            old[2],
            old[3],
        ]
    ), [len(error), int(error.sum()), len(ids), int(choose), band, len(ids[ids < 21])]


def device(s, k, kind, policy):
    R, _, _, _, ask, _ = agent.device(s, k, True)
    x, _, clean = u.collect(s, R, ask, 768, 6)
    level = int(src.net.fresh(s - 100 * k, 41).permutation(8)[k] // 2)
    lo, hi = ((0, 0), (1, 85), (86, 170), (171, 256))[level]
    size = 3 * int(src.net.fresh(s, 42).integers(lo, hi + 1))
    which = sorted(src.net.fresh(s, 46).choice(6, kind, replace=False).tolist())
    cond = np.logical_xor.reduce(x[:, which], axis=1, initial=False)
    priority = src.net.fresh(s, 38).exponential(size=768) / np.where(cond, 7.0, 1.0)
    y = clean.copy()
    y[np.argsort(priority, kind="stable")[:size]] *= -1
    split = src.net.fresh(s, 47).permutation(768)
    left = split[:192]
    pool = split[192:]
    valid = left[y[left] != 0]
    order = src.net.fresh(s, 43).permutation(256)
    record = []
    for bias in range(2):
        suspect = (pool[np.argsort(~x[pool, 0], kind="stable")] if bias else pool)[:256]
        assert not len(np.intersect1d(suspect, left))
        idx = suspect[order[:64]]
        obs = clean[idx]
        pair = [
            score(x, y, idx[:cap], valid, obs[:cap], suspect, policy[bias, j])
            for j, cap in enumerate((32, 64))
        ]
        record.append(pair)
    truth = y[valid] != clean[valid]
    out = []
    for bias, pair in enumerate(record):
        metrics = []
        for pred, stat in pair:
            assert pred.shape == (7, len(valid)) and np.all((pred >= 0) & (pred <= 1))
            metrics.append(
                [
                    stat,
                    np.square(pred - truth).sum(1).tolist(),
                    ((pred > 0.5) != truth).sum(1).tolist(),
                ]
            )
        out.append(
            [kind, level, bias, size, which, len(valid), int(truth.sum()), metrics]
        )
    return out


def batch(seed):
    policy = np.zeros((2, 2, 2), bool)
    gain = np.zeros((2, 2, 2))
    for kind, off in enumerate((22, 26, 60, 64)):
        for k in range(8):
            for b, entry in enumerate(device(seed + off + 100 * k, k, kind, policy)):
                for j, (st, sq, _) in enumerate(entry[7]):
                    gain[b, j, st[4]] += sq[5] - sq[1]
    policy = gain > 0
    return [
        r
        for i, j in enumerate((0, 6, 12, 18))
        for k in range(8)
        for r in device(seed + j + 100 * k, k, i, policy)
    ]


def study(seeds):
    return [batch(s) for s in seeds]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
