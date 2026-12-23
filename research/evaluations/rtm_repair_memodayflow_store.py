"""Collect two live diagnostic receipts and lagged feedback per stream."""

import sqlite3
from contextlib import closing
from operator import index

import numpy as np
import rtm_repair_memodaytree_store as store
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodaypair_plan import plan

_FEEDBACK = store._PROBE.replace("h.sku BETWEEN 0 AND 3", "h.sku BETWEEN 4 AND 7")


def _schedule(seed, streams, length, switch, low, high):
    n = streams * length
    rng = np.random.default_rng(seed + 1)
    initial = rng.integers(2, size=streams)
    flips = rng.random((streams, length - 1)) < switch
    changed = rng.integers(2, size=n)
    u = rng.random(n)
    item = 4 + rng.integers(4, size=n)
    korean = rng.integers(2, size=n)
    state = np.empty((streams, length), dtype=np.int64)
    state[:, 0] = initial
    state[:, 1:] = (initial[:, None] + flips.cumsum(1)) % 2
    keep = u < np.where(state.ravel(), high, low)
    return 2 * changed + keep, item, korean


def collect(seed, streams, length, switch, low, high, training=False):
    """Return stream-major public rows, with full target labels only in training."""
    seed, streams, length = map(index, (seed, streams, length))
    if streams < 1 or length < 1 or not all(0 <= p <= 1 for p in (switch, low, high)):
        raise ValueError("Expected positive dimensions and probabilities in [0, 1]")
    if not isinstance(training, (bool, np.bool_)):
        raise TypeError("Expected a Boolean training flag")
    n = streams * length
    a, h = matrix.public(seed, n)
    tree = plan(a, h)
    first, second = tree["first"], tree["second"]
    del tree
    if (
        first.shape != (n,)
        or second.shape != (n, 4)
        or any(
            x.dtype.kind not in "iu" or (x > 3).any() or (x < 0).any()
            for x in (first, second)
        )
        or (first[:, None] == second).any()
    ):
        raise ValueError("Expected two distinct diagnostic SKUs for every branch")
    fork, item, korean = _schedule(seed, streams, length, switch, low, high)
    probes = np.empty((n, 2), dtype=np.int64)
    receipts = np.empty_like(probes)
    previous = np.full(n, -1, dtype=np.int64)
    if training:
        label = np.empty(n, dtype=np.int64)
    reads = 0
    with closing(sqlite3.connect(":memory:")) as db:
        store._install(db, seed, a, h)

        def lookup(sql, row, sku):
            nonlocal reads
            args = int(fork[row]), row, int(sku)
            ((day,),) = db.execute(sql, args).fetchall()
            if day not in range(4):
                raise ValueError("Invalid day from SQLite")
            reads += 1
            return day

        for i in range(n):
            if i % length:
                previous[i] = lookup(_FEEDBACK, i - 1, item[i - 1])
                if training:
                    label[i - 1] = previous[i]
            r = lookup(store._PROBE, i, first[i])
            follow = second[i, r]
            probes[i] = first[i], follow
            receipts[i] = r, lookup(store._PROBE, i, follow)
            if training and (i + 1) % length == 0:
                label[i] = lookup(_FEEDBACK, i, item[i])
    if reads != 3 * n - (0 if training else streams):
        raise AssertionError("Unexpected number of SQL reads")
    result = {
        "a": a,
        "h": h,
        "item": item,
        "korean": korean,
        "probes": probes,
        "receipts": receipts,
        "previous": previous,
    }
    if training:
        result["label"] = label
    return result
