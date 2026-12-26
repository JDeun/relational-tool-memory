"""R1936. Exact shared threshold for one lookup with no access to development labels."""

import numpy as np
import rtm_carry_delivery_stopping_policy as policy
import torch

data = policy.data
PATH = data.PATH.with_name("rtm-autoresearch-1936-threshold.npz")


def choose(a, t):
    return np.concatenate([a >= t, np.ones_like(a[:, :1], bool)], axis=1).argmax(1)


def value(a, g, q, t):
    selected = choose(a, t)
    paid = np.take_along_axis(g, selected[:, None], axis=1)[:, 0]
    return float((paid * q).sum())


def curve(a, g, q):
    n, d, k = a.shape
    assert g.shape == (n, d + 1, k) and q.shape == (n, k)
    assert 0 <= a.min() <= a.max() < 1 and np.isfinite(g).all() and (q >= 0).all()
    np.testing.assert_allclose(q.sum(1), 1, atol=1e-12, rtol=0)
    prev = np.maximum.accumulate(a, axis=1)
    records = a > np.concatenate([-np.ones_like(a[:, :1]), prev[:, :-1]], axis=1)
    # Descending threshold changes a path from its next record to this one.
    next_slot = np.full((n, k), d)
    delta = np.empty_like(g[:, :d], dtype=float)
    for j in reversed(range(d)):
        old = np.take_along_axis(g, next_slot[:, None], axis=1)[:, 0]
        delta[:, j] = (g[:, j] - old) * q
        next_slot = np.where(records[:, j], j, next_slot)
    keys = a[records]
    moves = delta[records]
    order = np.argsort(-keys, kind="stable")
    v = keys[order]
    last = np.r_[v[:-1] != v[1:], True]
    levels = np.r_[1.0, v[last]]
    base = float((g[:, d] * q).sum())
    rewards = base + np.r_[0.0, moves[order].cumsum()[last]]
    assert (np.diff(levels) < 0).all()
    np.testing.assert_allclose(rewards[-1], value(a, g, q, 0), rtol=0, atol=1e-10)
    return levels, rewards


def optimal(a, g, q):
    ts, r = curve(a, g, q)
    i = np.argmax(r >= r.max() - 1e-13)
    t = float(ts[i])
    reward = value(a, g, q, t)
    assert abs(reward - r[i]) < 1e-10
    return {"threshold": t, "totalGain": reward, "levels": len(ts)}


def features(x):
    return x[:, data.INDEX, 1, 5]


def prepare():
    x, gain, prob, test = policy.batch()
    train = features(x.numpy())
    held = features(test.numpy())
    best = optimal(train, gain.numpy(), prob.numpy())
    with np.load(data.study.PATH, allow_pickle=False) as f:
        np.testing.assert_array_equal(choose(held, 0.01), f["decisions"][:, 0, 0])
    return {
        "source": np.array(policy.LOCK),
        "choice": choose(held, best["threshold"]).astype(np.uint8),
        **{k: np.array(v) for k, v in best.items()},
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    doc = prepare()
    data.save(PATH, doc)
    print(doc["threshold"], doc["totalGain"], doc["levels"])
