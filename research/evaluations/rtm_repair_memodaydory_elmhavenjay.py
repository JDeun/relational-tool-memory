"""Merge redundant condition partitions using visible design rows."""

import json
from itertools import combinations
from math import comb

import numpy as np
from rtm_repair_memodaydory_amberfieldtern import (
    agent,
    predict,
    prior,
    src,
    u,
)

SEEDS = range(224901001, 224901005)


class Archive(prior.Archive):
    def __init__(self, s, k, kind=None):
        super().__init__(s, k)
        self.kind = (
            int(src.net.fresh(s - 100 * k, 44).permutation(8)[k] % 4)
            if kind is None
            else kind
        )

    def device(self, s, k, old=False, regime=None):
        R, F, M, law, ask, test = agent.device(s, k, old, regime)
        if not old:
            return R, F, M, law, ask, test
        assert (s, k) == (self.seed, self.k)

        def wrapped(x, r):
            y = ask(x, r)
            self.data = y.copy()
            self.data.flags.writeable = False
            slot = int(src.net.fresh(s - 100 * k, 41).permutation(8)[k])
            self.level, self.biased = divmod(slot, 2)
            rng = src.net.fresh(s, 38)
            mix = rng.permutation(768)
            if self.biased:
                mix = mix[np.argsort(~x[mix, 0], kind="stable")]
            self.suspect = mix[:256]
            lo, hi = ((0, 0), (1, 85), (86, 170), (171, 256))[self.level]
            self.size = int(src.net.fresh(s, 42).integers(lo, hi + 1))
            bad = y.copy()
            mixdraw = src.net.fresh(s, 46)
            self.which = sorted(mixdraw.choice(6, self.kind, replace=False).tolist())
            cond = np.logical_xor.reduce(
                x[self.suspect][:, self.which], axis=1, initial=False
            )
            priority = rng.exponential(size=256) / np.where(cond, 7.0, 1.0)
            bad[self.suspect[np.argsort(priority, kind="stable")[: self.size]]] *= -1
            return bad

        return R, F, M, law, wrapped, test

    def open_view(self, key, chosen):
        if key.startswith("step"):
            assert len(chosen) == (32 if key == "step0" else 16)
            assert key == f"step{len([k for k in self.reads if k.startswith('step')])}"
            assert (
                len(np.unique(chosen)) == len(chosen)
                and np.isin(chosen, self.suspect).all()
            )
            if key == "step0":
                self.seen = set()
            assert not self.seen.intersection(chosen)
            self.seen.update(chosen.tolist())
            self.reads[key] = len(chosen)
            return self.data[chosen].copy()
        return super().open_view(key, chosen)


def columns(x):
    return np.stack(
        [
            np.logical_xor.reduce(x[:, idx], axis=1)
            for width in (1, 2, 3)
            for idx in combinations(range(6), width)
        ],
        axis=1,
    )


def candidates(x):
    raw = columns(x)
    same = raw ^ raw[:1]
    _, ids = np.unique(np.packbits(same, axis=0), axis=1, return_index=True)
    return raw, np.sort(ids[same[:, ids].any(0)])


def mixture(t, y, visible, prior):
    n = len(y)
    k = int(y.sum())
    a = t.sum(0)
    b = y.astype(int) @ t
    pred = np.where(visible, (1 + b) / (2 + a), (1 + k - b) / (2 + n - a))
    likelihood = np.array(
        [
            1 / ((i + 1) * comb(i, j) * (n - i + 1) * comb(n - i, k - j))
            for i, j in zip(a.tolist(), b.tolist(), strict=True)
        ]
    )
    pooled = 1 / ((n + 1) * comb(n, k))
    mass = prior if len(a) else 1.0
    w = likelihood * ((1 - mass) / max(1, len(a)))
    z = w.sum() + mass * pooled + (k == 0)
    return (pred @ w + mass * pooled * (k + 1) / (n + 2)) / z, w.sum() / z


def score(x, y, idx, left, observed, suspect):
    keep = y[idx] != 0
    error = observed[keep] != y[idx][keep]
    old, _ = predict(x[idx][keep], error, x[left])
    raw, ids = candidates(x[suspect])
    full = columns(x)
    np.testing.assert_array_equal(full[suspect], raw)
    vals = []
    stat = []
    for keys, prior0 in ((ids, 0.8), (ids, 0.5), (np.arange(41), 0.8)):
        pr, weight = mixture(
            full[idx[keep]][:, keys], error, full[left][:, keys], prior0
        )
        vals.append(pr)
        stat.append(float(weight))
    return np.stack(vals + list(old)), [len(error), int(error.sum()), len(ids), *stat]


def device(s, k, kind):
    book = Archive(s, k, kind)
    R, _, _, _, ask, _ = book.device(s, k, True)
    x, _, y = u.collect(s, R, ask, 768, 6)
    seq = src.net.fresh(s, 43).permutation(book.suspect)
    left = seq[64:]
    valid = left[y[left] != 0]
    book.reads = {}
    obs = book.open_view("uniform", seq[:64])
    both = [
        score(x, y, seq[:count], valid, obs[:count], book.suspect) for count in (32, 64)
    ]
    assert book.reads == {"uniform": 64}
    truth = y[valid] != book.data[valid]
    metrics = []
    for pred, stat in both:
        assert pred.shape == (7, len(valid)) and np.all((pred >= 0) & (pred <= 1))
        metrics.append(
            [
                stat,
                np.square(pred - truth).sum(1).tolist(),
                ((pred > 0.5) != truth).sum(1).tolist(),
            ]
        )
    return [
        kind,
        book.level,
        book.biased,
        book.size,
        book.which,
        len(valid),
        int(truth.sum()),
        metrics,
    ]


def study(seeds):
    return [
        [
            device(seed + j + 100 * k, k, i)
            for i, j in enumerate((0, 6, 12, 18))
            for k in range(8)
        ]
        for seed in seeds
    ]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
