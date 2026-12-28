"""Adaptive two-test policies on exact response classes. Outcomes stay in the simulator."""

import json

import numpy as np
import rtm_repair_memodaydory_lilacrail as c

SEEDS = range(61601001, 61601017)
ENV = np.array([[4, 2, 3, 1], [1, 3, 4, 2], [2, 1, 2, 5], [1, 4, 1, 4]]) / 10.0
RATE = np.array([0.05, 0.55, 0.9, 0.25])
ONE = (c.READ.T[:, None, :] == np.arange(2)[None, :, None]).astype(float)
TWO = ONE[:, :, None, None, :] * ONE[None, None, :, :, :]
MODES = ("now", "future", "single", "pair", "cause")


def prior(p, r=RATE):
    return np.stack([p * (1 - r), p * r], -1).reshape(*p.shape[:-1], 8)


def sample(rng, e):
    p = prior(ENV[e])
    record, key = c.wire(rng, e + 5)
    j = int(rng.choice(8, p=p))
    return (c.fold(record), p), (*c.simulator(record, key, j), j // 2)


def joint(w, p):
    return w / w.sum((2, 3), keepdims=True) * p[:, :, None, None]


def marg(z):
    pairs = z.sum(1)
    cause = z.sum(3).reshape(len(z), 4, 2, 64).sum(2).transpose(0, 2, 1)
    return np.concatenate((pairs, cause), axis=-1)


def scores(m):
    pair = m[..., :4]
    one = pair @ c.BITS
    best = np.maximum(one, pair.sum(-1, keepdims=True) - one)
    return np.concatenate(
        [
            best,
            best.mean(-1, keepdims=True),
            pair.max(-1, keepdims=True),
            m[..., 4:].max(-1, keepdims=True),
        ],
        -1,
    )


def decide(m):
    pair = m[..., :4]
    one = 2 * (pair @ c.BITS) > pair.sum(-1, keepdims=True) + 1.0e-13
    return np.column_stack(
        [one, pair.round(13).argmax(-1), m[..., 4:].round(13).argmax(-1)]
    )


def tables(m):
    a = (ONE.reshape(-1, 64) @ m).reshape(len(m), 6, 2, 8)
    b = (TWO.reshape(-1, 64) @ m).reshape(len(m), 6, 2, 6, 2, 8)
    return scores(a).sum(2), scores(b).sum(4)


def optimize(tables_, mode, steps):
    a, b = tables_
    i = MODES.index(mode)
    row = np.arange(len(a))
    if steps == 1:
        f = a[:, :, i].round(12).argmax(1)
        return f, None, a[row, f, i]
    v = b[..., i] - np.eye(6)[None, :, None, :] * 10
    q = v.max(3).sum(2)
    f = q.round(12).argmax(1)
    return f, v[row, f].round(12).argmax(-1), q[row, f]


def outcome(plan, read):
    f, b, _ = plan
    first = c.READ[read, f]
    keep = c.READ[:, f].T == first[:, None]
    if b is None:
        return keep
    k = b[np.arange(len(f)), first]
    return keep & (c.READ[:, k].T == c.READ[read, k, None])


def posterior(m, keep):
    w = (m * keep[:, :, None]).sum(1)
    return w / w[:, :4].sum(1, keepdims=True)


def grade(before, post, label, cause):
    truth = np.column_stack([c.BITS[label], label, cause])
    prev = decide(before) == truth
    now = decide(post) == truth
    return np.concatenate((now, now & ~prev, prev & ~now), 1).sum(0)


def gather(m, keys):
    read, label, cause = map(np.array, zip(*keys, strict=True))
    before = m.sum(1)
    tab = tables(m)
    plans = {k + str(i): optimize(tab, k, i) for i in (1, 2) for k in MODES}
    a, b = tab
    zero = np.zeros(len(m), int)
    plans.update(
        A=(zero, None, a[:, 0, 3]),
        B=(zero + 1, None, a[:, 1, 3]),
        AB=(zero, np.ones((len(m), 2), int), b[:, 0, :, 1, 3].sum(1)),
    )
    out = {"start": grade(before, before, label, cause).tolist()}
    for name, plan in plans.items():
        post = posterior(m, outcome(plan, read))
        out[name] = (
            np.r_[
                grade(before, post, label, cause),
                np.bincount(plan[0], minlength=6),
                plan[2].sum(),
            ]
            .round(9)
            .tolist()
        )
    return out


def trial(rng, e):
    data, key = zip(*(sample(rng, e) for _ in range(32)), strict=True)
    w, p = map(np.stack, zip(*data, strict=True))
    return gather(marg(joint(w, p)), key)


def study(seeds=SEEDS):
    def batch(rng):
        return [trial(rng, e) for e in range(4)]

    return [batch(np.random.default_rng(i)) for i in seeds]


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
