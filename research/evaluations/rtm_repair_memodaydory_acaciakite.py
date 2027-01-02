"""Replay an observation correction with a sealed second action."""

import json

import numpy as np
import rtm_repair_memodaydory_garnetdove as r

f, c, e, d, h, m = r.f, r.c, r.e, r.d, r.f.h, r.f.m
SEEDS = range(80701001, 80701007)


def build(t, plan):
    row = np.column_stack(
        [r.prefix(t, plan.first), *(r.block(t, plan.first, j) for j in plan.branches.T)]
    )
    assert row.shape[1] == 103
    return row


def lock(row, logged):
    held = row[:, 25:].reshape(-1, 3, 26)[np.arange(len(row)), logged + 1]
    return np.column_stack((row[:, :25], held))


def resolve(dev, plan, pair, y, j, z):
    state = r.fixed_state(pair, y)
    v = r.read(state, z)
    pick = plan.branches[np.arange(len(y)), y + 1]
    target = dev.w.task
    prior = np.take_along_axis(v.reshape(-1, 4, 3), target[:, :, None], axis=2)[:, :, 0]
    facts = h.query(dev.w)
    return pair, state, y, j, z, pick, v, m.infer(facts.side, facts.reading, prior)


def same(a, b):
    return all(
        u.shape == v.shape and u.tobytes() == v.tobytes()
        for u, v in zip(a, b, strict=True)
    )


def check(dev, net, mat, s, plan, saved, actual, late):
    i = plan.first
    n = len(i)
    before = np.zeros_like(actual) if late else -actual
    j = plan.branches[np.arange(n), 1 + before]
    z = c.execute(dev, j)
    pair = lock(saved, before)
    fresh = e.moments(d.posterior(c.prefix(dev), net), mat)
    policy = e.choose(e.grid(fresh), True)
    assert np.array_equal(i, policy.first)
    direct = np.column_stack((r.prefix(fresh, i), r.block(fresh, i, j)))
    refs = [resolve(dev, policy, direct, y, j, z) for y in (before, actual)]
    steps = []
    error = 0.0
    mismatch = 0
    for idx in (1, 0, 1):
        y = (before, actual)[idx]
        result = resolve(dev, plan, pair, y, j, z)
        steps.append(int(same(result, refs[idx])))
        assert np.array_equal(result[3], refs[0][3])
        v = f.posterior(net, s, (i, y, j, z)) @ net.target
        error = max(error, float(abs(v - result[6]).max()))
        mismatch += int((np.sign(v) != np.sign(result[6])).sum())
    affected = refs[0][5] != refs[1][5]
    own = i[:, None] // 2 == np.arange(4)
    valid = actual[:, None] != 0
    truth = h.query(dev.w).result
    old, new = [(v[-1] == truth).all(2) for v in refs]
    assert np.array_equal(refs[0][5], j)

    def tally(group):
        return [int((group & valid & mask).sum()) for mask in (new & ~old, old & ~new)]

    return {
        "exact": steps,
        "error": error,
        "sign": mismatch,
        "received": int(valid.sum()),
        "changed": int(affected.sum()),
        "own": tally(own),
        "other": tally(~own),
        "switched": tally(affected[:, None]),
    }


def assess(dev, net, mat):
    s = d.posterior(c.prefix(dev), net)
    t = e.moments(s, mat)
    plan = e.choose(e.grid(t), True)
    saved = build(t, plan)
    actual = c.execute(dev, plan.first)
    return {
        key: check(dev, net, mat, s, plan, saved, actual, late)
        for key, late in (("bad", False), ("late", True))
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    mat = e.matrix(net)
    return [assess(c.draw(rng, 96, i), net, mat) for i in range(c.NENV)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
