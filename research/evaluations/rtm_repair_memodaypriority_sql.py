"""Read-only synthetic service for conflicting receipts at a fixed version."""

import sqlite3

import numpy as np
from rtm_repair_memodaymigration_sql import _index

_RATES = (0.9, 0.7, 0.5)
_HISTORY = """
SELECT a, b, CASE WHEN step = first_vote THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE step < 2 ORDER BY policy, step
"""
_PROBE = """
SELECT a, b, CASE WHEN source = ? THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE policy = ? AND step = ?
"""


def _install(db, seed, regime):
    rng = np.random.default_rng(seed)
    source = rng.integers(2, size=64)
    preferred_first = rng.integers(2, size=8).astype(bool)
    u = rng.random(64)
    # The preferred position is fair, independently of the true source. Its
    # reliability varies by regime without changing the draw for any policy.
    first_correct = preferred_first.repeat(8) ^ (u >= _RATES[regime])
    first_vote = np.where(first_correct, source, 1 - source)

    # Five different ordered pairs per policy, sampled independently of votes.
    codes = rng.permuted(np.broadcast_to(np.arange(56), (64, 56)), axis=1)[:, :5]
    a = codes // 7
    b = (a + 1 + codes % 7) % 8
    with db:
        db.execute("""CREATE TABLE policies (
            policy INTEGER PRIMARY KEY CHECK(policy BETWEEN 0 AND 63),
            source INTEGER NOT NULL CHECK(source IN (0, 1)),
            first_vote INTEGER NOT NULL CHECK(first_vote IN (0, 1))
        )""")
        db.execute("""CREATE TABLE orders (
            policy INTEGER NOT NULL, step INTEGER NOT NULL CHECK(step BETWEEN 0 AND 4),
            a INTEGER NOT NULL CHECK(a BETWEEN 0 AND 7),
            b INTEGER NOT NULL CHECK(b BETWEEN 0 AND 7 AND b != a),
            PRIMARY KEY (policy, step), UNIQUE (policy, a, b)
        ) WITHOUT ROWID""")
        db.executemany(
            "INSERT INTO policies VALUES (?, ?, ?)",
            np.column_stack((np.arange(64), source, first_vote)).tolist(),
        )
        db.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?)",
            np.column_stack(
                (
                    np.repeat(np.arange(64), 5),
                    np.tile(np.arange(5), 64),
                    a.ravel(),
                    b.ravel(),
                )
            ).tolist(),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Failed to seal priority database")


class Service:
    """Expose two disputed historical receipts and individually selected probes."""

    def __init__(self, seed, regime):
        self._seed = _index(seed, "seed")
        self._regime = _index(regime, "regime", len(_RATES))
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
        rows = self._connection().execute(_HISTORY).fetchall()
        return np.asarray(rows, dtype=np.int64).reshape(64, 2, 3)

    def query(self, policy, attempt, corrupt):
        policy = _index(policy, "policy", 64)
        attempt = _index(attempt, "attempt", 3)
        if not isinstance(corrupt, (bool, np.bool_)):
            raise TypeError("Expected a boolean corruption flag")
        params = (int(corrupt), policy, attempt + 2)
        row = self._connection().execute(_PROBE, params).fetchone()
        if row is None:
            raise RuntimeError("Missing diagnostic order")
        return np.asarray(row, dtype=np.int64)


def labels(seed, regime):
    """Rebuild clean labels on a separate connection for scoring only."""
    with Service(seed, regime) as service:
        rows = (
            service._connection()
            .execute("SELECT source FROM policies ORDER BY policy")
            .fetchall()
        )
    return np.asarray(rows, dtype=np.int64).reshape(64)
