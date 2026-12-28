"""Condition on a final second reading before retaining a revisable first one."""

import json

import numpy as np
import rtm_repair_memodaydory_garnetdove as r

d, e, f, c = r.d, r.e, r.f, r.c
SEEDS = range(81301001, 81301007)


def pack(t, plan):
    common = r.prefix(t, plan.first)
    distinct = np.ones_like(plan.branches, dtype=bool)
    for j in (1, 2):
        distinct[:, j] = (plan.branches[:, :j] != plan.branches[:, j, None]).all(1)
    row, col = np.where(distinct)
    probe = plan.branches[row, col]
    ix = np.cumsum(distinct.ravel()).reshape(distinct.shape) - 1
    data = np.column_stack(
        (
            r.reduce(t[row, 0, 1 + probe]),
            r.reduce(t[row, 1 + plan.first[row], 1 + probe]),
        )
    )
    lookup = np.where(
        plan.branches[:, None, :] == plan.branches[:, :, None], ix[:, None, :], -1
    )
    lookup = np.where(distinct[:, None, :], lookup, -1).max(2)
    assert lookup.min() >= 0 and np.array_equal(probe[lookup], plan.branches)
    assert data.size + common.size == int((25 + 26 * r.nchoices(plan)).sum())
    return common, data, lookup


def seal(buf, y):
    common, data, lookup = buf
    return np.column_stack((common, data[lookup[np.arange(len(y)), y + 1]]))


def transpose(pair):
    return np.column_stack((pair[:, :12], pair[:, 25:38], pair[:, 12:25], pair[:, 38:]))


def assess(dev, net, mat):
    s = d.posterior(c.prefix(dev), net)
    t = e.moments(s, mat)
    plan = e.choose(e.grid(t), True)
    buf = pack(t, plan)
    i, y, j, z = f.execute(dev, plan, 0.9)
    pair = seal(buf, y)
    np.testing.assert_array_equal(pair[:, 25:], r.block(t, i, j))
    p = r.fixed_state(transpose(pair), z)
    saved = r.read(p, y)
    error = 0.0
    mismatch = 0
    for entry in (-y, 0 * y, y):
        v = r.read(p, entry)
        ref = r.read(r.fixed_state(pair, entry), z)
        raw = f.posterior(net, s, (i, entry, j, z)) @ net.target
        error = max(error, float(abs(ref - v).max()), float(abs(raw - v).max()))
        mismatch += int(
            ((np.sign(v) != np.sign(ref)) | (np.sign(v) != np.sign(raw))).sum()
        )
    assert v.tobytes() == saved.tobytes()
    assert p.tobytes() == r.fixed_state(transpose(pair), z).tobytes()
    flipped = r.read(r.fixed_state(pair, y), -z)
    scores = d.grade(dev, {"final": saved, "changed": flipped}, "final")
    return {
        "hist": np.bincount(r.nchoices(plan), minlength=4)[1:].tolist(),
        "error": error,
        "mismatch": mismatch,
        "scores": scores,
        "received": int(abs(z).sum()),
        "reversed": int((np.sign(flipped) != np.sign(saved)).sum()),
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
