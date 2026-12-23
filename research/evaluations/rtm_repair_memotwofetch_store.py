"""R8404. Account-scoped SQLite history and two sequential delivery probes."""

import sqlite3
from operator import index

import numpy as np
import rtm_repair_memomatrix_data as matrix
from rtm_repair_memodaypair_plan import plan

_HISTORY = """
SELECT p0, p1, p2, p3, archived
FROM history WHERE store = ? ORDER BY sku
"""
_PROBE = """
SELECT CASE
           WHEN h.archived != h.original AND ((c.flags >> h.sku) & 1) = 1
               THEN h.archived
           ELSE CASE c.provider
               WHEN 0 THEN h.p0 WHEN 1 THEN h.p1 WHEN 2 THEN h.p2 WHEN 3 THEN h.p3
           END
       END
FROM history AS h JOIN current_account AS c ON c.store = h.store
WHERE c.fork = 0 AND h.store = ? AND h.sku = ? AND h.sku BETWEEN 0 AND 3
"""


def _provision(db, seed, n, choice):
    """Install a single matched world per account without reading current outcomes."""
    rng = np.random.default_rng(seed)
    b = matrix._history(db, rng, n)[2]
    switched = (b + rng.integers(1, 4, size=n)) % 4
    fork = np.random.default_rng(choice).integers(4, size=n)
    provider = np.where(fork >= 2, switched, b)
    flags = 255 * (fork % 2)
    db.execute("""
        CREATE TABLE current_account (
            fork INTEGER, store INTEGER, provider INTEGER, flags INTEGER,
            PRIMARY KEY (fork, store)
        ) WITHOUT ROWID
    """)
    db.executemany(
        "INSERT INTO current_account VALUES (0, ?, ?, ?)",
        ((i, int(provider[i]), int(flags[i])) for i in range(n)),
    )
    db.commit()
    db.execute("PRAGMA query_only = ON")


class Store:
    """Open after route selection. A blocked route must never invoke fetch."""

    def __init__(self, seed=840401, n=192, choice=840402):
        self.seed, self.n, self.choice = index(seed), index(n), index(choice)
        if self.n <= 0:
            raise ValueError("A store requires at least one account")
        self.db = None
        self.reads = []
        self.queries = []

    def __enter__(self):
        if self.db is not None:
            raise RuntimeError("Store already open")
        db = sqlite3.connect(":memory:")
        try:
            _provision(db, self.seed, self.n, self.choice)
        except BaseException:
            db.close()
            raise
        self.db = db
        self.reads.clear()
        self.queries.clear()
        return self

    def __exit__(self, *exc):
        self.db.close()
        self.db = None

    def _probe(self, ix, sku):
        if not 0 <= sku < 4:
            raise ValueError("Only diagnostic SKUs may be queried")
        (day,) = self.db.execute(_PROBE, (ix, sku)).fetchone()
        self.queries.append((ix, sku, day))
        return day

    def fetch(self, ix):
        """Read only this account's public records and the two requested receipts."""
        if isinstance(ix, bool) or not isinstance(ix, (int, np.integer)):
            raise TypeError("Expected a single integer account index")
        ix = int(ix)
        if not 0 <= ix < self.n:
            raise ValueError("Account index out of range")
        if self.db is None:
            raise RuntimeError("Store is closed")
        self.reads.append(ix)
        rows = np.asarray(self.db.execute(_HISTORY, (ix,)).fetchall(), dtype=np.int64)
        a, h = rows[:, :4].T.copy(), rows[:, 4].copy()
        tree = plan(a[None], h[None])
        first = int(tree["first"][0])
        r = self._probe(ix, first)
        second = int(tree["second"][0, r])
        if second == first:
            raise ValueError("Repeated probe")
        s = self._probe(ix, second)
        return {
            "a": a,
            "h": h,
            "first": first,
            "second": second,
            "r": r,
            "s": s,
            "oracle": tree["oracle"][0, 5 + 4 * r + s].copy(),
        }
