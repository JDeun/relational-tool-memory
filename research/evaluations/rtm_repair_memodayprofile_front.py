"""CPU request preparation from raw notices and two replayed SQL receipts."""

import sqlite3

import numpy as np
from rtm_repair_memodayanchor_names import normalize


def _codes(x, shape, lo=0):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in "iu" or np.any((a < lo) | (a > 7)):
        raise ValueError("Invalid order data")
    return a.astype(np.int64, copy=True)


def _indices(x, n):
    a = np.asarray(x)
    if a.ndim != 1 or (
        a.size and (a.dtype.kind not in "iu" or np.any((a < 0) | (a >= n)))
    ):
        raise ValueError("Expected a vector of valid request indices")
    return a.astype(np.int64, copy=False)


class Front:
    """Provision once, then run uncached preparation for each request."""

    def __init__(self, public, orders):
        prompts = np.asarray(public["prompts"])
        places = np.asarray(public["places"])
        if prompts.ndim != 1 or places.shape != (len(prompts), 2):
            raise ValueError("Each notice needs one pair of places")
        self.prompts = prompts.tolist()
        self.places = places.tolist()
        n = len(orders["test_offers"])
        self.offers = _codes(orders["test_offers"], (n, 4, 8))
        self.archive = _codes(orders["test_archive"], (n, 8))
        self.sku = _codes(orders["test_sku"], (n,), 4)
        receipts = _codes(orders["test_observed"], (n, 2))
        self.calls = 0
        self.db = sqlite3.connect(":memory:")
        try:
            with self.db:
                self.db.execute(
                    "CREATE TABLE receipt (order_id INTEGER, sku INTEGER, day INTEGER NOT NULL, "
                    "PRIMARY KEY (order_id, sku)) WITHOUT ROWID"
                )
                self.db.executemany(
                    "INSERT INTO receipt VALUES (?, ?, ?)",
                    ((i, j, int(receipts[i, j])) for i in range(n) for j in (0, 1)),
                )
            self.db.execute("PRAGMA query_only = ON")
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def close(self):
        self.db.close()

    def __exit__(self, *exc):
        self.close()

    def fetch(self, pids, oids):
        """Mark each notice and infer a supplier using both scoped reads."""
        p = _indices(pids, len(self.prompts))
        o = _indices(oids, len(self.sku))
        if len(p) != len(o):
            raise ValueError("Expected matching request and order counts")
        marked, reversed_roles = [], []
        replies = np.empty((len(p), 2), dtype=np.int64)
        for i, (pid, oid) in enumerate(zip(p.tolist(), o.tolist(), strict=True)):
            text, other = normalize(self.prompts[pid], self.places[pid])
            marked.append(text)
            reversed_roles.append(other)
            for probe in (0, 1):
                row = self.db.execute(
                    "SELECT day FROM receipt WHERE order_id=? AND sku=?", (oid, probe)
                ).fetchone()
                self.calls += 1
                if row is None:
                    raise ValueError("Missing diagnostic receipt")
                replies[i, probe] = row[0]
        matches = (self.offers[o, :, :2] == replies[:, None, :]).all(axis=2)
        if np.any(matches.sum(axis=1) != 1):
            raise ValueError("Receipts must identify exactly one supplier")
        sku = self.sku[o]
        days = np.column_stack(
            (self.archive[o, sku], self.offers[o, matches.argmax(1), sku])
        )
        return marked, reversed_roles, days
