"""Matched synthetic policy changes and independently addressable SQL probes."""

import sqlite3
from contextlib import closing

import numpy as np

_HISTORY = """
SELECT a, b, CASE WHEN old = error THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE step < 2 ORDER BY policy, step
"""
_CHANGED = "SELECT changed FROM policies ORDER BY policy"
_PROBE = """
SELECT a, b, CASE WHEN source = ? THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE policy = ? AND step = ?
"""


def _index(value, name, limit=None):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"Expected an integer {name}")
    if value < 0 or (limit is not None and value >= limit):
        raise ValueError(f"Invalid {name}")
    return int(value)


def _install(db, seed, regime):
    rng = np.random.default_rng(seed)
    changed = np.concatenate([rng.permutation([0] * 4 + [1] * 4) for _ in range(8)])
    old = rng.integers(2, size=64)
    flip = rng.integers(2, size=8)
    independent = rng.integers(2, size=64)
    exceptions = rng.random(64) < 0.2
    errors = rng.random((64, 2)) < 0.2

    # Each of the 56 codes represents a unique ordered pair of unequal offers.
    codes = rng.permuted(np.broadcast_to(np.arange(56), (64, 56)), axis=1)[:, :5]
    a = codes // 7
    b = (a + 1 + codes % 7) % 8
    shared = np.repeat(flip, 8)
    switch = (shared, shared ^ exceptions, independent)[regime]
    source = old ^ (changed & switch)
    with db:
        db.execute("""CREATE TABLE policies (
            policy INTEGER PRIMARY KEY,
            old INTEGER NOT NULL CHECK(old IN (0, 1)),
            changed INTEGER NOT NULL CHECK(changed IN (0, 1)),
            source INTEGER NOT NULL CHECK(source IN (0, 1) AND (changed OR source = old))
        )""")
        db.execute("""CREATE TABLE migration (
            cohort INTEGER PRIMARY KEY, flip INTEGER NOT NULL CHECK(flip IN (0, 1))
        )""")
        db.execute("""CREATE TABLE orders (
            policy INTEGER NOT NULL, step INTEGER NOT NULL CHECK(step BETWEEN 0 AND 4),
            a INTEGER NOT NULL CHECK(a BETWEEN 0 AND 7),
            b INTEGER NOT NULL CHECK(b BETWEEN 0 AND 7 AND b != a),
            error INTEGER NOT NULL CHECK(error IN (0, 1) AND (step < 2 OR error = 0)),
            PRIMARY KEY (policy, step), UNIQUE (policy, a, b)
        ) WITHOUT ROWID""")
        db.executemany("INSERT INTO migration VALUES (?, ?)", enumerate(flip.tolist()))
        db.executemany(
            "INSERT INTO policies VALUES (?, ?, ?, ?)",
            np.column_stack((np.arange(64), old, changed, source)).tolist(),
        )
        db.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
            np.column_stack(
                (
                    np.repeat(np.arange(64), 5),
                    np.tile(np.arange(5), 64),
                    a.ravel(),
                    b.ravel(),
                    np.pad(errors, ((0, 0), (0, 3))).ravel(),
                )
            ).tolist(),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Could not seal migration service")


class Service:
    """Expose historical receipts and one selected diagnostic per query."""

    def __init__(self, seed: int, regime: int):
        self._seed = _index(seed, "seed")
        self._regime = _index(regime, "regime", 3)
        self._db = None

    def __enter__(self):
        if self._db is not None:
            raise RuntimeError("Service already open")
        db = sqlite3.connect(":memory:")
        try:
            _install(db, self._seed, self._regime)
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

    def history(self):
        db = self._connection()
        rows = np.asarray(db.execute(_HISTORY).fetchall(), dtype=np.int64)
        changed = np.asarray(db.execute(_CHANGED).fetchall(), dtype=np.int64)
        return rows.reshape(64, 2, 3), changed.reshape(64)

    def query(self, policy: int, attempt: int, corrupt: bool):
        """Read diagnostic 0, 1 or 2, flipping the selected answer inside SQLite."""
        policy = _index(policy, "policy", 64)
        attempt = _index(attempt, "attempt", 3)
        if not isinstance(corrupt, (bool, np.bool_)):
            raise TypeError("Expected a boolean corruption flag")
        params = (int(corrupt), policy, attempt + 2)
        row = self._connection().execute(_PROBE, params).fetchone()
        if row is None:
            raise RuntimeError("Missing diagnostic order")
        return np.asarray(row, dtype=np.int64)


def labels(seed: int, regime: int):
    """Rebuild a separate clean database for scoring after decisions are locked."""
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, _index(seed, "seed"), _index(regime, "regime", 3))
        rows = db.execute("SELECT old, source FROM policies ORDER BY policy").fetchall()
        flips = db.execute("SELECT flip FROM migration ORDER BY cohort").fetchall()
    old, source = np.asarray(rows, dtype=np.int64).T
    return {
        "old": old,
        "source": source,
        "flip": np.asarray(flips, dtype=np.int64).reshape(8),
    }
