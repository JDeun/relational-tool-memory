"""R8649. Reveal one diagnostic delivery day for each preselected destination."""

import sqlite3
from contextlib import closing

import numpy as np

_QUERY = """
SELECT offer.day FROM routing JOIN offer USING (policy, source)
WHERE policy = ? AND destination = ?
"""


def _provision(db, offers):
    """Each pair of destinations shares two offers but has independent routing."""
    with db:
        db.execute(
            """CREATE TABLE offer (
                policy INTEGER NOT NULL, source INTEGER NOT NULL CHECK(source IN (0,1)),
                day INTEGER NOT NULL CHECK(day BETWEEN 0 AND 7),
                PRIMARY KEY(policy, source), UNIQUE(policy, day)) WITHOUT ROWID"""
        )
        db.execute(
            """CREATE TABLE routing (
                policy INTEGER NOT NULL, destination INTEGER NOT NULL CHECK(destination IN (0,1)),
                source INTEGER NOT NULL CHECK(source IN (0,1)),
                PRIMARY KEY(policy, destination)) WITHOUT ROWID"""
        )
        db.executemany(
            "INSERT INTO offer VALUES (?, ?, ?)",
            ((p, s, int(day)) for (p, s), day in np.ndenumerate(offers)),
        )
        # Canonical policy ID omits the destination and ends in the two rule bits.
        db.executemany(
            "INSERT INTO routing VALUES (?, ?, ?)",
            ((p, d, (p >> (1 - d)) & 1) for p in range(256) for d in (0, 1)),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Could not seal diagnostic database")


def observe(mask, perm):
    """Run exactly two independent probes per eight arrivals and per reader."""
    selected, order = np.asarray(mask), np.asarray(perm)
    if selected.shape != (2, 3, 6, 512) or selected.dtype != bool:
        raise ValueError(
            "Expected Boolean decisions for two models, three seeds and six readers"
        )
    if not np.all(selected.reshape(-1, 8).sum(axis=1) == 2):
        raise ValueError("Each batch of eight must spend exactly two probes")
    if (
        order.shape != (512,)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(512))
    ):
        raise ValueError("Expected shuffled-to-canonical permutation of 512 requests")
    order = order.astype(np.int64, copy=False)
    rng = np.random.default_rng(864802)
    offers = np.array(
        [rng.choice(8, size=2, replace=False) for _ in range(256)], dtype=np.int64
    )
    candidates = offers[order // 2]
    observed = np.full(selected.shape, -1, dtype=np.int64)
    calls = 0
    with closing(sqlite3.connect(":memory:")) as db:
        _provision(db, offers)
        for model, seed, reader, row in np.argwhere(selected):
            key = divmod(int(order[row]), 2)
            response = db.execute(_QUERY, key).fetchone()
            calls += 1
            if response is None or response[0] not in candidates[row]:
                raise RuntimeError("Missing or invalid diagnostic response")
            observed[model, seed, reader, row] = response[0]
    if calls != 2 * 3 * 6 * 64 * 2 or not np.array_equal(observed >= 0, selected):
        raise AssertionError("Diagnostic availability or observation budget changed")
    return {
        "candidates": candidates,
        "observed": observed,
        "calls": np.asarray(calls, dtype=np.int64),
    }
