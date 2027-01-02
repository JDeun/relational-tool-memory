"""Two sequential, diagnostic-only SQL reads per model, account, fork and policy."""

import sqlite3
from contextlib import closing
from operator import index

import numpy as np
import rtm_repair_memomatrix_data as matrix

_PROBE = """
SELECT CASE
           WHEN h.archived != h.original AND ((c.flags >> h.sku) & 1) = 1
               THEN h.archived
           ELSE CASE c.provider
               WHEN 0 THEN h.p0 WHEN 1 THEN h.p1 WHEN 2 THEN h.p2 WHEN 3 THEN h.p3
           END
       END
FROM history AS h JOIN current_account AS c ON c.store = h.store
WHERE c.fork = ? AND h.store = ? AND h.sku = ? AND h.sku BETWEEN 0 AND 3
"""


def _install(db, seed, a, h):
    """Match the four provider and exception forks without materializing outcomes."""
    n = len(h)
    rng = np.random.Generator(np.random.PCG64(index(seed)))
    recorded, archived, previous = matrix._history(db, rng, n)
    np.testing.assert_array_equal(recorded, a)
    np.testing.assert_array_equal(archived, h)
    switched = (previous + rng.integers(1, 4, size=n, dtype=np.int64)) % 4
    db.execute("""
        CREATE TABLE current_account (
            fork INTEGER, store INTEGER, provider INTEGER, flags INTEGER,
            PRIMARY KEY (fork, store)
        ) WITHOUT ROWID
    """)
    # Stable/revoke, stable/retain, switch/revoke, switch/retain.
    for fork, providers in enumerate((previous, previous, switched, switched)):
        flags = 255 * (fork % 2)
        db.executemany(
            "INSERT INTO current_account VALUES (?, ?, ?, ?)",
            (
                (fork, store, provider, flags)
                for store, provider in enumerate(providers.tolist())
            ),
        )
    db.commit()
    db.execute("PRAGMA query_only = ON")


def execute(seed, a, h, first, second):
    """Query both models' five fixed question trees on each matched account."""
    a, h, first, second = map(np.asarray, (a, h, first, second))
    n = len(h)
    if (
        not n
        or a.shape != (n, 4, 8)
        or h.shape != (n, 8)
        or first.shape != (2, n, 5)
        or second.shape != (2, n, 5, 4)
        or any(
            x.dtype.kind not in "iu" or (x < 0).any() or (x > 3).any()
            for x in (a, h, first, second)
        )
        or (first[..., None] == second).any()
    ):
        raise ValueError("Expected public profiles and two distinct diagnostic SKUs")
    probes = np.empty((2, n, 4, 5, 2), dtype=np.int64)
    replies = np.empty_like(probes)
    reads = 0
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed, a, h)

        def lookup(fork, store, item):
            nonlocal reads
            if not 0 <= item < 4:
                raise ValueError("Only diagnostic items can be read")
            ((reply,),) = db.execute(_PROBE, (fork, store, item)).fetchall()
            reads += 1
            if reply not in (0, 1, 2, 3):
                raise ValueError("Invalid SQL response")
            return reply

        for model, store, fork, policy in np.ndindex(probes.shape[:-1]):
            item = int(first[model, store, policy])
            r = lookup(fork, store, item)
            follow = int(second[model, store, policy, r])
            s = lookup(fork, store, follow)
            probes[model, store, fork, policy] = item, follow
            replies[model, store, fork, policy] = r, s
    if reads != 2 * 2 * n * 4 * 5:
        raise AssertionError("The two-query budget was not met")
    return {"probes": probes, "replies": replies}
