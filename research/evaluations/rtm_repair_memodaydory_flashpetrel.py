"""Budgeted experiments and conditional scoring on exactly the requested outcomes."""

import json

import numpy as np
import rtm_repair_memodaydory_orangehawk as o

SEEDS = range(53601001, 53601033)
SIZE = 16
BUDGET = 6


def utility(m):
    p = m @ o.BITS
    return np.stack((np.maximum(p, m.sum(-1, keepdims=True) - p).mean(-1), m.max(-1)))


def gains(est):
    m, z = est
    den = m.sum(1)
    base = utility(m) / den
    gain = utility(z).sum(-1) / den[None, :, None] - base[:, :, None]
    return base, gain


def allocate(gain, ids, priority=None, budget=BUDGET):
    # Stable first occurrence for equal gain at 12 places.
    g = gain.round(12)
    probe = g.argmax(2)[:, ids] + 1
    value = g.max(2) if priority is None else priority.round(12)
    idx = np.argsort(-value[:, ids], axis=2, kind="stable")[:, :, :budget]
    plan = np.zeros_like(probe)
    np.put_along_axis(plan, idx, np.take_along_axis(probe, idx, 2), 2)
    assert np.all((plan > 0).sum(2) == budget)
    return plan


def random_plan(rng, ids):
    p = np.zeros_like(ids)
    for row in p:
        row[rng.choice(SIZE, BUDGET, replace=False)] = rng.integers(1, 5, size=BUDGET)
    return np.stack([p, p])


def decisions(est):
    return (o.action(est[0]), o.action(est[1]))


def correct(pred):
    a, j = pred
    return (a[..., None, :] == o.BITS, j[..., None, None] == np.arange(16)[:, None])


def effects(dec, true):
    # Conditional on the initial reports. Entries 1..4 only average over one future test.
    v, w = true
    p = o.normalize(v)
    z = w / v.sum(1)[:, None, None, None]
    rows = []
    for pre, post in zip(correct(dec[0]), correct(dec[1]), strict=True):
        base = (p * pre.mean(-1)).sum(-1)
        old = pre[:, None, None, :, :]
        fixed = (z * (~old & post).mean(-1)).sum((-2, -1))
        lost = (z * (old & ~post).mean(-1)).sum((-2, -1))
        f = np.column_stack((np.zeros(16), fixed))
        l = np.column_stack((np.zeros(16), lost))
        rows.append(np.stack([base[:, None] + f - l, f, l], axis=2))
    return np.stack(rows)


def measure(effects, ids, plan):
    return effects[np.arange(2)[:, None, None], ids[None, :, :], plan].mean(axis=(1, 2))


def draw(rng, true, batches=8):
    return rng.choice(16, (batches, SIZE), p=true[0].sum(1))


def policies(rng, arms, ids):
    plans = {k: allocate(gains(t)[1], ids) for k, t in arms.items()}
    base, g = gains(arms["joint"])
    plans.update(random=random_plan(rng, ids), uncertain=allocate(g, ids, 1 - base))
    return plans


def evaluate(rng, arms, true, ids):
    plans = policies(rng, arms, ids)
    ref = plans["joint"]
    plans["oracle"] = allocate(gains(true)[1], ids)
    cache = {
        k: effects(decisions(t), true) for k, t in {**arms, "oracle": true}.items()
    }
    return {
        k: np.stack(
            [
                measure(cache.get(k, cache["joint"]), ids, v),
                measure(cache.get(k, cache["joint"]), ids, ref),
            ]
        )
        .round(10)
        .tolist()
        for k, v in plans.items()
    }


def one(rng, i, n):
    arms, true = o.fixture(rng, i, n)
    return evaluate(rng, arms, true, draw(rng, true))


def study(seeds=SEEDS):
    def trial(seed):
        rng = np.random.default_rng(seed)
        return [[one(rng, i, n) for i in range(4)] for n in (48, 192)]

    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
