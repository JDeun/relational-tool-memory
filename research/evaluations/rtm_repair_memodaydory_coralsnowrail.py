"""Decide when to pool damage using uniform confirmations only."""

import json
from math import comb

import numpy as np
from rtm_repair_memodaydory_amberfieldtern import (
    agent,
    predicates,
    predict,
    prior,
    src,
    u,
)

SEEDS = range(223901001, 223901005)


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
            priority = rng.exponential(size=256) / np.where(cond, 8.0, 1.0)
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


def leave(x, error):
    t = predicates(x)
    n = len(t)
    k = int(error.sum())
    a = t.sum(0)
    b = error.astype(int) @ t
    size = np.where(t, a, n - a)
    fail = np.where(t, b, k - b)
    y = error[:, None].astype(int)
    pred = (fail + 1 - y) / (size + 1)
    chance = np.where(y, fail, size - fail) / (size + 1)
    weights = np.array(
        [
            1 / ((i + 1) * comb(i, j) * (n - i + 1) * comb(n - i, k - j))
            for i, j in zip(a.tolist(), b.tolist(), strict=True)
        ]
    )
    w = weights / chance
    spike = k == error.astype(int)
    mix = (w * pred).sum(1) / (w.sum(1) + 22 * spike)
    pool = np.where(spike, 1 / (n + 1) ** 2, (k - error.astype(int) + 1) / (n + 1))
    return mix, pool


def benefit(x, error):
    if not len(x):
        return 0.0
    a, b = leave(x, error)
    return float(np.mean((b - error) ** 2 - (a - error) ** 2))


def score(x, y, idx, left, observed):
    keep = y[idx] != 0
    xx = x[idx][keep]
    error = observed[keep] != y[idx][keep]
    pred, _ = predict(xx, error, x[left])
    gain = benefit(xx, error)
    choose = [int(gain > v) for v in (0.01, 0.0, 0.02)]
    return np.stack([pred[0] if val else pred[2] for val in choose] + list(pred)), [
        len(error),
        int(error.sum()),
        gain,
        *choose,
    ]


def device(s, k, kind):
    book = Archive(s, k, kind)
    R, _, _, _, ask, _ = book.device(s, k, True)
    x, _, y = u.collect(s, R, ask, 768, 6)
    seq = src.net.fresh(s, 43).permutation(book.suspect)
    left = seq[64:]
    valid = left[y[left] != 0]
    book.reads = {}
    obs = book.open_view("uniform", seq[:64])
    both = [score(x, y, seq[:count], valid, obs[:count]) for count in (32, 64)]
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
