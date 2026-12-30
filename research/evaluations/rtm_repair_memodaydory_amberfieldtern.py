"""Average conditional damage models using only verified historical events."""

import json
from itertools import combinations
from math import comb

import numpy as np
from rtm_repair_memodaydory_maplefernrail import agent, prior, src, u

SEEDS = range(222901001, 222901005)


def predicates(x):
    return np.column_stack(
        [
            np.zeros(len(x), bool),
            x,
            *[x[:, a] ^ x[:, b] for a, b in combinations(range(6), 2)],
        ]
    )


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
            mixdraw = src.net.fresh(s, 45)
            self.which = (
                0,
                2,
                int(mixdraw.choice([1, 3, 4, 5, 6])),
                int(mixdraw.integers(7, 22)),
            )[self.kind]
            priority = rng.exponential(size=256) / np.where(
                predicates(x[self.suspect])[:, self.which], 9.0, 1.0
            )
            bad[self.suspect[np.argsort(priority, kind="stable")[: self.size]]] *= -1
            return bad

        return R, F, M, law, wrapped, test


def predict(x, error, future):
    t = predicates(x)
    f = predicates(future)
    counts = t.sum(0)
    hits = error.astype(int) @ t
    n = len(x)
    k = int(error.sum())
    p = np.where(f, (hits + 1) / (counts + 2), (k - hits + 1) / (n - counts + 2))
    weights = np.array(
        [
            1.0 / ((a + 1) * comb(a, b) * (n - a + 1) * comb(n - a, k - b))
            for a, b in zip(counts.tolist(), hits.tolist(), strict=True)
        ]
    )

    def model(scale):
        w = weights.copy()
        w[0] *= scale
        total = w.sum() + (21 + scale) * (k == 0)
        return p @ (w / total), w / total

    mixed, posterior = model(1)
    balanced, _ = model(21)
    pooled = (k + 1) / (n + 2) if k else 1 / (n + 2) ** 2
    constant = np.ones(len(f))
    return np.stack(
        [mixed, balanced, constant * pooled, constant * (k / n if n else 0.5)]
    ), posterior


def device(s, k, kind):
    book = Archive(s, k, kind)
    R, _, _, _, ask, _ = book.device(s, k, True)
    x, _, y = u.collect(s, R, ask, 768, 6)
    seq = src.net.fresh(s, 43).permutation(book.suspect)
    idx, left = seq[:64], seq[64:]
    book.reads = {}
    observed = book.open_view("uniform", idx)
    keep = y[idx] != 0
    error = observed[keep] != y[idx][keep]
    valid = left[y[left] != 0]
    pred, post = predict(x[idx][keep], error, x[valid])
    assert (
        book.reads == {"uniform": 64}
        and pred.shape == (4, len(valid))
        and np.all((pred >= 0) & (pred <= 1))
    )
    truth = y[valid] != book.data[valid]
    brier = np.square(pred - truth).sum(1)
    wrong = ((pred > 0.5) != truth).sum(1)
    return [
        kind,
        book.level,
        book.biased,
        book.size,
        book.which,
        len(error),
        int(error.sum()),
        len(valid),
        int(truth.sum()),
        brier.tolist(),
        wrong.tolist(),
        [
            float(1 - post.sum()),
            float(post[0]),
            float(post[1:7].sum()),
            float(post[7:].sum()),
        ],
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
