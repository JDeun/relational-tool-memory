"""Paired SQL worlds with indistinguishable reports and two monitor controls."""

import sqlite3

import numpy as np
from rtm_repair_memodaymigration_sql import _index


def generate(n, seed, high, low):
    """Draw one common history and swap the roles of two independent flips."""
    n = _index(n, "sample count")
    if not n or not 0 <= low <= high <= 1:
        raise ValueError("Expected positive n and 0 <= low <= high <= 1")
    rng = np.random.default_rng(_index(seed, "seed"))
    old = rng.integers(2, size=(n, 8, 8), dtype=np.int64)
    u = rng.random((n, 8)) < high
    v = rng.random((n, 8)) < low
    s = np.stack([u, v]).astype(np.int64)
    noise = rng.random((n, 8)) < 0.10
    return {"old": old, "s": s, "b": s[::-1].copy(), "noise": noise}


def _install(db, hidden):
    old, s, b, noise = (np.asarray(hidden[k]) for k in ("old", "s", "b", "noise"))
    if old.ndim != 3 or not len(old) or old.shape[1:] != (8, 8):
        raise ValueError("Expected eight groups with eight policies each")
    n = len(old)
    if s.shape != (2, n, 8) or noise.shape != (n, 8) or not np.array_equal(s[::-1], b):
        raise ValueError("Invalid twin arrangement")
    for arr in old, s, b, noise:
        if arr.dtype.kind not in "biu" or arr.min() < 0 or arr.max() > 1:
            raise ValueError("Expected binary data")

    # One group per row. 255 - history complements all eight packed bits.
    # Store u and v only once. They represent (s, b) in twin 0 and (b, s) in twin 1.
    history = np.packbits(old, axis=-1)
    columns = (x.ravel().tolist() for x in (history, s[0], s[1], noise))
    with db:
        db.execute("""CREATE TABLE bank (
            address INTEGER PRIMARY KEY,
            history INTEGER NOT NULL CHECK(history BETWEEN 0 AND 255),
            u INTEGER NOT NULL CHECK(u IN (0,1)),
            v INTEGER NOT NULL CHECK(v IN (0,1)),
            noise INTEGER NOT NULL CHECK(noise IN (0,1))
        )""")
        db.executemany(
            "INSERT INTO bank VALUES (?,?,?,?,?)",
            zip(range(n * 8), *columns, strict=True),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Failed to seal SQL service")
    return n


class Service:
    """Read-only observations shared across twins and indexed zero-sentinel probes."""

    def __init__(self, hidden):
        self._hidden = hidden
        self._db = None

    def __enter__(self):
        if self._db is not None:
            raise RuntimeError("Service already open")
        db = sqlite3.connect(":memory:")
        try:
            self._n = _install(db, self._hidden)
        except BaseException:
            db.close()
            raise
        self._db = db
        return self

    def __exit__(self, *args):
        self._db.close()
        self._db = None

    def _connection(self):
        if self._db is None:
            raise RuntimeError("Use Service as a context manager")
        return self._db

    def _read(self, sql):
        rows = self._connection().execute(sql).fetchall()
        packed = np.asarray(rows, dtype=np.uint8).T.reshape(2, self._n, 8, 1)
        return np.unpackbits(packed, axis=-1).astype(np.int64)

    def observe(self):
        """Read the same two visible fields in either twin."""
        old, report = self._read("""
            SELECT history, CASE WHEN u != v THEN 255-history ELSE history END
            FROM bank ORDER BY address
        """)
        return old, report

    def check(self, indices):
        """Read the two requested zero-sentinel outputs per world, in query order."""
        db = self._connection()
        ids = np.asarray(indices)
        if ids.shape != (self._n, 2):
            raise ValueError("Expected two groups per pair of worlds")
        if ids.dtype.kind not in "iu":
            raise TypeError("Expected integer group indices")
        if ids.min() < 0 or ids.max() >= 8 or np.any(ids[:, 0] == ids[:, 1]):
            raise ValueError("Select two distinct groups in range 0 through 7")
        addresses = 8 * np.arange(self._n)[:, None] + ids.astype(np.int64)
        # A known zero traverses the monitor, without the policy switch.
        query = "SELECT v != noise, u != noise FROM bank WHERE address = ?"
        rows = [db.execute(query, (i,)).fetchone() for i in addresses.ravel().tolist()]
        return np.asarray(rows, dtype=np.int64).T.reshape(2, self._n, 2)

    def truth(self):
        """Training labels or held-out scoring only."""
        return self._read("""
            SELECT CASE WHEN u THEN 255-history ELSE history END,
                   CASE WHEN v THEN 255-history ELSE history END
            FROM bank ORDER BY address
        """)
