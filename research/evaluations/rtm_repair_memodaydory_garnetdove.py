"""Pending state for a precommitted adaptive action rather than a fixed pair."""

import json

import numpy as np
import rtm_repair_memodaydory_garnetcrow as f

c, d, e = f.c, f.d, f.e
SEEDS = range(80501001, 80501007)


def reduce(z):
    return np.column_stack((z[:, :12], z[:, 12:].sum(1)))


def prefix(t, first):
    ix = np.arange(len(t))
    return np.column_stack((t[:, 0, 0, :12], reduce(t[ix, 1 + first, 0])))


def block(t, first, second):
    ix = np.arange(len(t))
    return np.column_stack(
        (reduce(t[ix, 0, 1 + second]), reduce(t[ix, 1 + first, 1 + second]))
    )


def compress(t, plan):
    i, branches = plan
    stages = []
    for v in e.Y:
        pair = block(t, i, branches[:, v + 1])
        stages.append(pair[:, :13] + v * pair[:, 13:])
    return np.column_stack((prefix(t, i), *stages))


def next_state(buf, y):
    gain = buf[:, 25:].reshape(-1, 3, 13)[np.arange(len(buf)), 1 + y]
    bias = buf[:, :12] + y[:, None] * buf[:, 12:24]
    return np.column_stack((bias, gain)) / (1 + y * buf[:, 24])[:, None]


def read(pending, z):
    return (pending[:, :12] + z[:, None] * pending[:, 12:24]) / (
        1 + z * pending[:, 24]
    )[:, None]


def fixed_state(buf, y):
    left = buf[:, 25:38] + y[:, None] * buf[:, 38:51]
    return (
        np.column_stack((buf[:, :12] + y[:, None] * buf[:, 12:24], left))
        / (1 + y * buf[:, 24])[:, None]
    )


def nchoices(plan):
    a, b, c0 = plan.branches.T
    return 1 + (a != b).astype(int) + ((a != c0) & (b != c0))


def assess(dev, net, mat):
    s = d.posterior(c.prefix(dev), net)
    t = e.moments(s, mat)
    plan = e.choose(e.grid(t), True)
    buf = compress(t, plan)
    counts = nchoices(plan)
    i, y, j, z = f.execute(dev, plan, 0.9)
    pending = next_state(buf, y)
    pred = read(pending, z)
    compact = np.column_stack((buf[:, :25], block(t, i, plan.branches[:, 0])))
    final = read(fixed_state(compact, y), z)
    assert (buf.shape[1], compact.shape[1], pending.shape[1]) == (64, 51, 25)
    reduced = np.where((counts == 1)[:, None], final, pred)
    truth = f.posterior(net, s, (i, y, j, z)) @ net.target
    scores = d.grade(dev, {"full": truth, "compact": pred, "variable": reduced}, "full")
    diff = [float(abs(v - truth).max()) for v in (pred, reduced)]
    mismatch = [int((np.sign(v) != np.sign(truth)).sum()) for v in (pred, reduced)]
    return {
        "scores": scores,
        "error": diff,
        "sign": mismatch,
        "hist": np.bincount(counts, minlength=4)[1:].tolist(),
    }


def trial(seed):
    rng = np.random.default_rng(seed)
    net = d.train(rng)
    mat = e.matrix(net)
    return [assess(c.draw(rng, 128, i), net, mat) for i in range(c.NENV)]


def study(seeds=SEEDS):
    return [trial(seed) for seed in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
