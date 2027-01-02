"""Incrementally count correct decisions as a shared reread threshold falls."""

from collections import defaultdict

import numpy as np


def scan(gain, before, after, peer):
    """Return descending strict thresholds and pooled reads, hits and pair hits.

    Only the two leaders of each eight-request group can become eligible.
    Report counts before each tied set of leaders enters, then once after
    the last set enters. Each pair counts once per order and seed.
    """
    gain, before, after, peer = map(np.asarray, (gain, before, after, peer))
    rows = np.arange(256)
    if (
        gain.shape != (3, 256)
        or gain.dtype != np.float64
        or not np.isfinite(gain).all()
        or any(a.shape != (3, 256, 32) or a.dtype != np.bool_ for a in (before, after))
    ):
        raise ValueError("Expected finite float64 gains and two Boolean hit panels")
    if (
        peer.shape != (256,)
        or peer.dtype != np.int64
        or (peer < 0).any()
        or (peer >= 256).any()
        or (peer == rows).any()
        or not np.array_equal(peer[peer], rows)
    ):
        raise ValueError("Expected distinct, reciprocal policy partners")

    events = defaultdict(list)
    for seed, scores in enumerate(gain):
        for start in range(0, 256, 8):
            # Python's stable sort retains arrival order for equal scores.
            leaders = sorted(
                range(start, start + 8), key=scores.__getitem__, reverse=True
            )
            for row in leaders[:2]:
                events[scores[row]].append((seed, row))
    levels = sorted(events, reverse=True)
    with np.errstate(over="ignore", under="ignore"):
        bottom = np.nextafter(levels[-1], -np.inf)
    thresholds = np.asarray([*levels, bottom], dtype=np.float64)
    counts = np.empty((len(thresholds), 3), dtype=np.int64)
    active = before.copy()
    left = rows[rows < peer]
    reads = 0
    hits = np.count_nonzero(active)
    both = np.count_nonzero(active[:, left] & active[:, peer[left]])
    for i, threshold in enumerate(levels):
        counts[i] = reads, hits, both
        for seed, row in events[threshold]:
            old, new = active[seed, row], after[seed, row]
            # A tied partner may already have changed. Use its current state
            # so the two changes telescope to a single net pair difference.
            other = active[seed, peer[row]]
            both += np.count_nonzero(new & other) - np.count_nonzero(old & other)
            hits += np.count_nonzero(new) - np.count_nonzero(old)
            reads += 1
            active[seed, row] = new
    counts[-1] = reads, hits, both
    return thresholds, counts
