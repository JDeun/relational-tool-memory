"""Paired SKU receipts under a hidden carrier/warehouse channel assignment."""

import sqlite3
from contextlib import closing
from operator import index

import numpy as np

# Both diagnostic SKUs are returned together. The caller chooses the physical
# intervention, while the private route selects the flag each SKU responds to.
_QUERY = """
SELECT CASE WHEN (CASE r.carrier WHEN 0 THEN :carrier ELSE :warehouse END)
            THEN a.changed ELSE a.original END,
       CASE WHEN (CASE r.carrier WHEN 1 THEN :carrier ELSE :warehouse END)
            THEN b.changed ELSE b.original END
FROM route r
JOIN sku a ON a.account = r.account AND a.channel = 0
JOIN sku b ON b.account = r.account AND b.channel = 1
WHERE r.account = :account AND r.era = :era
"""


def _pairs(rng, shape):
    """Independent uniform ordered pairs of different day codes."""
    first = rng.integers(0, 8, size=shape, dtype=np.int64)
    second = (first + rng.integers(1, 8, size=shape, dtype=np.int64)) % 8
    return np.stack((first, second), axis=-1)


def _install(db, emissions, old, new):
    with db:
        db.execute(
            """CREATE TABLE sku (
                account INTEGER NOT NULL, channel INTEGER NOT NULL CHECK(channel IN (0,1)),
                original INTEGER NOT NULL CHECK(original BETWEEN 0 AND 7),
                changed INTEGER NOT NULL CHECK(changed BETWEEN 0 AND 7 AND changed != original),
                PRIMARY KEY(account, channel)) WITHOUT ROWID"""
        )
        db.execute(
            """CREATE TABLE route (
                account INTEGER NOT NULL, era INTEGER NOT NULL CHECK(era IN (0,1)),
                carrier INTEGER NOT NULL CHECK(carrier IN (0,1)),
                PRIMARY KEY(account, era)) WITHOUT ROWID"""
        )
        db.executemany(
            "INSERT INTO sku VALUES (?, ?, ?, ?)",
            (
                (i, k, *pair)
                for i, rows in enumerate(emissions.tolist())
                for k, pair in enumerate(rows)
            ),
        )
        db.executemany(
            "INSERT INTO route VALUES (?, ?, ?)",
            (
                (i, era, k)
                for era, row in enumerate((old, new))
                for i, k in enumerate(row.tolist())
            ),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Could not seal the diagnostic service")


def generate(seed, n):
    """Return public day codes and a separate private ledger of evaluation labels."""
    if isinstance(n, (bool, np.bool_)) or not isinstance(n, (int, np.integer)):
        raise TypeError("Expected an integer number of accounts")
    n = index(n)
    if n <= 0 or n % 4:
        raise ValueError("Expected a positive multiple of four accounts")
    rng = np.random.default_rng(seed)
    grid = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.int64)
    old, swap = np.vstack([rng.permutation(grid) for _ in range(n // 4)]).T
    new = old ^ swap
    status = np.stack([rng.permutation(grid) for _ in range(n)])
    emissions = _pairs(rng, (n, 2))
    dates = _pairs(rng, (n,))
    history = np.empty((3, n, 2), dtype=np.int64)
    current = np.empty((n, 4, 2), dtype=np.int64)
    calls = 0
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, emissions, old, new)

        def query(account, era, carrier, warehouse):
            nonlocal calls
            response = db.execute(
                _QUERY,
                {
                    "account": account,
                    "era": era,
                    "carrier": carrier,
                    "warehouse": warehouse,
                },
            ).fetchone()
            calls += 1
            if response is None:
                raise RuntimeError("Unavailable diagnostic account")
            return response

        for i, flags in enumerate(status.tolist()):
            history[0, i] = query(i, 0, 0, 0)
            history[1, i] = query(i, 0, 1, 0)
            history[2, i] = query(i, 1, 1, 0)
            for j, (carrier, warehouse) in enumerate(flags):
                current[i, j] = query(i, 1, carrier, warehouse)
    if calls != 7 * n:
        raise AssertionError("Unexpected diagnostic budget")
    return (
        {
            "base": history[0],
            "oldProbe": history[1],
            "newProbe": history[2],
            "current": current,
            "dates": dates,
            "calls": np.asarray(calls, dtype=np.int64),
        },
        {"status": status, "oldChannel": old, "newChannel": new},
    )


def infer(base, probe, current):
    """Decode carrier then warehouse, using only a baseline and carrier-only probe."""
    base, probe, current = map(np.asarray, (base, probe, current))
    if (
        base.ndim != 2
        or not len(base)
        or base.shape[1] != 2
        or probe.shape != base.shape
        or current.shape != (len(base), 4, 2)
    ):
        raise ValueError("Expected two SKU readings for each account and condition")
    for days in (base, probe, current):
        if days.dtype.kind not in "iu" or np.any((days < 0) | (days >= 8)):
            raise ValueError("Expected integer day codes in [0, 7]")
    response = probe != base
    if not np.all(response.sum(axis=1) == 1):
        raise ValueError("A carrier intervention must change exactly one SKU")
    signs = np.where(current == base[:, None, :], np.int64(1), np.int64(-1))
    return np.where(response[:, 1, None, None], signs[:, :, ::-1], signs)
