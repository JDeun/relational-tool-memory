"""Two noisy deliveries, an optional clean intervention and four unseen orders.

A policy picks column A (bit zero) or B (bit one) for every order. Each order
has two distinct dates. SQL reverses the selected column only on independently
corrupted historical receipts. The intervention uses a fresh clean order and
is queried only when the two historical receipts imply opposite columns.
The public panel is numeric so that both languages receive identical evidence.
"""

import sqlite3
from contextlib import closing

import numpy as np

SEED = 874301
_N = 64
# Rows 0 and 1 are historical, row 2 is the intervention and rows 3–6 are future.
_DELIVER = """
SELECT a, b, CASE WHEN source = reversal THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE policy = ? AND step = ?
"""
_OFFERS = "SELECT a, b FROM orders WHERE step >= 3 ORDER BY policy, step"
_EVALUATE = """
SELECT source, CASE WHEN source = 0 THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE step >= 3 ORDER BY policy, step
"""


def _pairs(rng, shape):
    first = rng.integers(8, size=shape)
    second = (first + rng.integers(1, 8, size=shape)) % 8
    return np.stack((first, second), axis=-1)


def _install(db, seed):
    """Build the sealed service. Only SQL statements can retrieve its records."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("Expected an integer seed")
    rng = np.random.default_rng(seed)
    source = np.concatenate([rng.permutation([0] * 4 + [1] * 4) for _ in range(8)])
    history = _pairs(rng, (_N, 2))
    noise = rng.random((_N, 2)) < 0.20
    future = np.stack([rng.permutation(8) for _ in range(_N)]).reshape(_N, 4, 2)
    # Reserve a fresh intervention in every policy so that exercising one
    # never changes the random stream for another or its future orders.
    probe = _pairs(rng, (_N, 1))
    dates = np.concatenate((history, probe, future), axis=1)
    with db:
        db.execute("""CREATE TABLE policies (
            policy INTEGER PRIMARY KEY, source INTEGER NOT NULL CHECK(source IN (0, 1))
        )""")
        db.execute("""CREATE TABLE orders (
            policy INTEGER NOT NULL, step INTEGER NOT NULL,
            a INTEGER NOT NULL CHECK(a BETWEEN 0 AND 7),
            b INTEGER NOT NULL CHECK(b BETWEEN 0 AND 7 AND b != a),
            reversal INTEGER NOT NULL CHECK(reversal IN (0, 1) AND (step < 2 OR reversal = 0)),
            PRIMARY KEY (policy, step)
        ) WITHOUT ROWID""")
        db.executemany("INSERT INTO policies VALUES (?, ?)", enumerate(source.tolist()))
        db.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
            (
                (i, j, a, b, int(noise[i, j]) if j < 2 else 0)
                for i, rows in enumerate(dates.tolist())
                for j, (a, b) in enumerate(rows)
            ),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Could not seal the policy service")


def inputs(seed=SEED):
    """Read only historical receipts, necessary interventions and future offers."""
    histories = np.empty((_N, 2, 3), dtype=np.int64)
    probe = np.full((_N, 3), -1, dtype=np.int64)
    choice = np.empty(_N, dtype=np.int64)
    calls = np.zeros(_N, dtype=np.int64)
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed)
        for i in range(_N):
            for j in range(2):
                histories[i, j] = db.execute(_DELIVER, (i, j)).fetchone()
            left, right = histories[i, :, 2] == histories[i, :, 1]
            if left == right:
                choice[i] = left
            else:
                probe[i] = db.execute(_DELIVER, (i, 2)).fetchone()
                calls[i] += 1
                choice[i] = probe[i, 2] == probe[i, 1]
        future = np.asarray(db.execute(_OFFERS).fetchall(), dtype=np.int64).reshape(
            _N, 4, 2
        )
    return {
        "histories": histories,
        "probe": probe,
        "choice": choice,
        "future": future,
        "calls": calls,
    }


def labels(seed=SEED):
    """Evaluate only after prediction lock, querying all clean future deliveries."""
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed)
        rows = np.asarray(db.execute(_EVALUATE).fetchall(), dtype=np.int64).reshape(
            _N, 4, 2
        )
    return {"source": rows[:, 0, 0].copy(), "target": rows[:, :, 1].copy()}
