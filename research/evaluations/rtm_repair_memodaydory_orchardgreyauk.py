"""Test spike-at-zero calibration under informative damage and rank-dependent review."""

import json

import numpy as np
from rtm_repair_memodaydory_maplefernrail import (
    Ledger,
    agent,
    order,
    prior,
    src,
    u,
)
from rtm_repair_memodaydory_maplefernrail import (
    plan as baseline,
)

SEEDS = range(221901001, 221901005)


class Archive(prior.Archive):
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
            priority = rng.exponential(size=256) / np.where(
                x[self.suspect, 1], 4.0, 1.0
            )
            bad[self.suspect[np.argsort(priority, kind="stable")[: self.size]]] *= -1
            return bad

        return R, F, M, law, wrapped, test


def selected(first, rank, random):
    assert len(np.unique(rank)) == len(rank) == len(random) == 256
    a, b = (rank, random) if first else (random, rank)
    head = a[:32]
    other = b[~np.isin(b, head)][:32]
    return np.r_[other, head] if first else np.r_[head, other]


def plan(key, R, M, events, seq, log, full=False, audit=None, s=None):
    if key in ("rank", "uniform", "all"):
        return baseline(key, R, M, events, seq, log, full)
    rank = baseline("rank", R, M, events, seq, log, full)
    if audit is not None:
        baseline("influence", R, M, events, seq, log, full, audit)
    random = src.net.fresh(s, 43).permutation(seq)
    # Only 32 events can be removed before filling the first 32 ranks.
    ranked = np.r_[rank, seq[~np.isin(seq, rank)]]
    return selected(key != "opposite", ranked, random)


def trust(y, clean):
    n = int(np.count_nonzero(y[:32]))
    k = int(np.sum(y[:32] != clean[:32]))
    assert k <= n
    d = n + 2
    return (n, k, d * d - 2, d * d) if k == 0 else (n, k, n - 2 * k, d)


def device(s, k):
    book = Archive(s, k)
    R, _, M, _, ask, _ = book.device(s, k, True)
    events = u.collect(s, R, ask, 768, 6)
    x, _r, y = events
    seq = order(s, book.suspect)
    log = Ledger(R, M, events)
    book.reads = {}
    trials = []
    measures = []
    for first in (True, False):
        audit = []
        name = "influence" if first else "opposite"
        ids = plan(name, R, M, events, seq, log, audit=audit, s=s)
        clean = book.open_view(name, ids)
        n, z, num, den = trust(y[ids], clean)
        random = ids[:32]
        l = np.setdiff1d(seq, ids)
        assert len(l) == 192
        trials.append(
            [
                n,
                z,
                num,
                den,
                audit[-1],
                int(np.sum(y[ids] != clean)),
                int(np.count_nonzero(y[ids])),
                int(np.count_nonzero(x[l, 1])),
            ]
        )
        measures.append((l, random))
    assert sum(book.reads.values()) == 128

    # Scoring starts here, after both plans and estimates are frozen.
    def counts(j):
        return [int(np.count_nonzero(y[j])), int(np.sum(y[j] != book.data[j]))]

    for t, (l, random) in zip(trials, measures, strict=True):
        assert t[:2] == counts(random)
        t.extend(counts(l))
        assert [t[6] + t[8], t[5] + t[9]] == counts(seq)
    return [book.level, book.biased, book.size, *counts(seq), *trials]


def study(seeds):
    return [
        [device(seed + j + 100 * k, k) for j in (0, 6, 12, 18) for k in range(8)]
        for seed in seeds
    ]


if __name__ == "__main__":
    print(json.dumps(study(SEEDS), sort_keys=True, allow_nan=False))
