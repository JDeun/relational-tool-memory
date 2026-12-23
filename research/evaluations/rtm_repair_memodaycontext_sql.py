"""R8518. Paired delivery probes with an independent archived exception.

One private in-memory database serves n isolated accounts. Each account
issues two read-only SELECTs, for SKU 0 then 1, for 2n lookups in total.
No target SKU or exception is installed in the diagnostic service.
"""

import sqlite3
from contextlib import closing
from operator import index

import numpy as np

_QUERY = """
SELECT catalog.day FROM catalog JOIN current USING (account, provider)
WHERE account = ? AND sku = ?
"""


def _read(offers, active):
    n = len(offers)
    observed = np.empty((n, 2), dtype=np.int64)
    with closing(sqlite3.connect(":memory:")) as db:
        with db:
            db.execute("BEGIN")
            db.execute(
                """CREATE TABLE current (
                   account INTEGER PRIMARY KEY, provider INTEGER NOT NULL)"""
            )
            db.execute(
                """CREATE TABLE catalog (
                   account INTEGER, provider INTEGER, sku INTEGER CHECK(sku IN (0, 1)),
                   day INTEGER NOT NULL CHECK(day BETWEEN 0 AND 7),
                   PRIMARY KEY (account, provider, sku)) WITHOUT ROWID"""
            )
            db.executemany(
                "INSERT INTO current VALUES (?, ?)", enumerate(active.tolist())
            )
            db.executemany(
                "INSERT INTO catalog VALUES (?, ?, ?, ?)",
                (
                    (i, j, k, int(offers[i, j, k]))
                    for i in range(n)
                    for j in range(4)
                    for k in range(2)
                ),
            )
        db.execute("PRAGMA query_only = ON")
        if db.execute("PRAGMA query_only").fetchone() != (1,):
            raise RuntimeError("Read-only mode unavailable")
        count = 0
        for i in range(n):
            for k in range(2):
                ((day,),) = db.execute(_QUERY, (i, k)).fetchall()
                observed[i, k] = day
                count += 1
        if count != 2 * n:
            raise AssertionError("Incorrect diagnostic budget")
    return observed


def _codes(x, shape, lo=0, hi=7):
    x = np.asarray(x)
    if x.shape != shape or x.dtype.kind not in "iu" or (x < lo).any() or (x > hi).any():
        raise ValueError("Invalid delivery table or day codes")
    return x.astype(np.int64, copy=False)


def candidates(d, replies):
    """Recover the personal and provider days without access to a provider ID."""
    raw = np.asarray(d["offers"])
    if not raw.ndim or not len(raw):
        raise ValueError("Empty offers")
    n = len(raw)
    offers = _codes(raw, (n, 4, 8))
    archive = _codes(d["archive"], (n, 8))
    sku = _codes(d["sku"], (n,), 4, 7)
    replies = _codes(replies, (n, 2))
    # Each coordinate alone gives exactly two suppliers. The Cartesian
    # product must have no repeated pair, including pairs not queried.
    ordered = np.sort(offers, axis=1)
    if (
        (ordered[:, 0, :2] != ordered[:, 1, :2]).any()
        or (ordered[:, 2, :2] != ordered[:, 3, :2]).any()
        or (ordered[:, 1, :2] == ordered[:, 2, :2]).any()
        or (np.diff(ordered[:, :, 2:], axis=1) == 0).any()
    ):
        raise ValueError("Malformed supplier columns")
    pairs = offers[..., 0] * 8 + offers[..., 1]
    if (np.diff(np.sort(pairs, axis=1), axis=1) == 0).any():
        raise ValueError("Duplicate diagnostic pair")
    fits = (offers[:, :, :2] == replies[:, None, :]).all(axis=2)
    if not (fits.sum(axis=1) == 1).all():
        raise ValueError("No supplier matches both replies")
    rows = np.arange(n)
    personal = archive[rows, sku]
    if (offers[rows, :, sku] == personal[:, None]).any():
        raise ValueError("Archived exception overlaps the regular schedule")
    if not (((offers != archive[:, None, :]).sum(axis=2) == 1).sum(axis=1) == 1).all():
        raise ValueError("Archive must contain a single historical exception")
    return np.column_stack((personal, offers[rows, fits.argmax(1), sku]))


def generate(seed, n):
    """Draw the previous and active suppliers independently and uniformly."""
    if isinstance(n, (bool, np.bool_)) or isinstance(seed, (bool, np.bool_)):
        raise TypeError("Expected a seed and positive account count")
    seed, n = index(seed), index(n)
    if seed < 0 or n <= 0:
        raise ValueError("Expected a nonnegative seed and positive account count")
    rng = np.random.Generator(np.random.PCG64(seed))
    rows = np.arange(n)
    # Separate permutations per account and SKU. Position four is a uniform
    # draw from the days not assigned to any of the four suppliers.
    days = rng.permuted(
        np.broadcast_to(np.arange(8, dtype=np.int64), (n, 8, 8)), axis=2
    )
    offers = days[:, :, :4].transpose(0, 2, 1).copy()
    pair = rng.permuted(np.broadcast_to(np.arange(4), (n, 4)), axis=1)
    offers[:, :, 0] = np.take_along_axis(days[:, 0, :2], pair // 2, axis=1)
    offers[:, :, 1] = np.take_along_axis(days[:, 1, :2], pair % 2, axis=1)
    old = rng.integers(4, size=n)
    active = rng.integers(4, size=n)
    sku = rng.integers(4, 8, size=n, dtype=np.int64)
    archive = offers[rows, old].copy()
    archive[rows, sku] = days[rows, sku, 4]
    observed = _read(offers, active)
    flipped = rng.integers(2, size=n)
    changed = observed.copy()
    other = (observed[rows, flipped] == days[rows, flipped, 0]).astype(np.int64)
    changed[rows, flipped] = days[rows, flipped, other]
    d = {
        "offers": offers,
        "archive": archive,
        "sku": sku,
        "observed": observed,
        "changed": changed,
    }
    original = candidates(d, observed)
    np.testing.assert_array_equal(original[:, 1], offers[rows, active, sku])
    if (
        not ((observed != changed).sum(axis=1) == 1).all()
        or (original[:, 1] == candidates(d, changed)[:, 1]).any()
    ):
        raise AssertionError(
            "A single altered reply must identify a competing supplier"
        )
    return d
