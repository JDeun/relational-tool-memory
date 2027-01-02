"""Online policies get one fresh check per device and see no other outcomes."""

import json

import numpy as np
import rtm_repair_memodaydory_junewren as j

d = j.d
SEEDS = range(60601001, 60601017)


def choose(w, mode, fallback):
    p = w.sum(1)
    if mode == "flat":
        return fallback
    if mode == "state":
        m = w.sum(-1)
        y = m[:, :, 1:]
        n = m.sum(-1, keepdims=True) - y

        def risk(z):
            return z[:, 0] * z[:, 1] / np.maximum(z.sum(1), 1.0e-100)

        return 1 + (risk(y) + risk(n)).round(12).argmin(1)
    return d.next_index(p, mode, np.zeros((len(p), 8), bool))


def simulate(data, key, mode):
    joint, _, index = data
    states, loc, label = key
    streams, n = states.shape
    prior = np.full(streams, 0.1)
    out = []
    for t in range(n):
        w = joint[:, t] * np.stack((1 - prior, prior), 1)[:, :, None, None]
        w = w / w.sum((1, 2, 3), keepdims=True)
        ix = choose(w, mode, index[:, t])
        found = ix == loc[:, t]
        after = w * j.check(ix, found)[:, None]
        post = after / after.sum((1, 2, 3), keepdims=True)
        est = post[:, 1].sum((1, 2))
        next_prior = j.RATE + (1 - 2 * j.RATE) * est
        old = d.decide(w.sum((1, 2)))
        scores = d.grade(post.sum(1), old, label[:, t])
        err = (est - states[:, t]) ** 2
        future = (
            (next_prior - states[:, t + 1]) ** 2 if t + 1 < n else np.zeros(streams)
        )
        out.append(np.column_stack((found, err, future, scores)))
        prior = next_prior
    return np.stack(out).sum(0).round(9)


def study(seeds=SEEDS):
    def sample(rng):
        return [j.prepare(rng, e) for e in range(4)]

    samples = [row for seed in seeds for row in sample(np.random.default_rng(seed))]

    def batch(u):
        return tuple(map(np.stack, zip(*u, strict=True)))

    data, key = map(batch, zip(*samples, strict=True))
    return {
        k: simulate(data, key, k).reshape(len(seeds), 4, -1).tolist()
        for k in ("find", "pair", "state", "flat")
    }


if __name__ == "__main__":
    print(json.dumps(study(), sort_keys=True, allow_nan=False))
