"""Locker reservations with a version signal and three clean checks per group.

Column A is source zero and B source one. Two historical assignments use the
old policy with independent reporting errors. Only a new version can switch
the source. Each strategy gets its own SQL reads of the same diagnostic order.
"""

import sqlite3
from contextlib import closing

import numpy as np

SEED = 875301
TIES = 875302
# Steps 0 and 1 are historical orders. Step 2 is the diagnostic order.
# Future offers at steps 3 through 6 reveal no policy outcomes to inputs().
_HISTORY = """
SELECT a, b, CASE WHEN old = error THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE step < 2 ORDER BY policy, step
"""
_CHANGED = "SELECT changed FROM policies ORDER BY policy"
_PROBE = """
SELECT a, b, CASE WHEN source = 0 THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE step = 2 AND policy = ?
"""
_FUTURE = "SELECT a, b FROM orders WHERE step >= 3 ORDER BY policy, step"
_SCORE = """
SELECT old, source, CASE WHEN source = 0 THEN a ELSE b END
FROM orders JOIN policies USING (policy)
WHERE step >= 3 ORDER BY policy, step
"""


def _rng(seed):
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("Expected an integer seed")
    return np.random.default_rng(seed)


def _balanced(rng):
    return np.concatenate([rng.permutation([0] * 4 + [1] * 4) for _ in range(8)])


def _pairs(rng, count):
    first = rng.integers(8, size=(64, count))
    second = (first + rng.integers(1, 8, size=first.shape)) % 8
    return np.stack((first, second), axis=-1)


def _install(db, seed):
    rng = _rng(seed)
    old = _balanced(rng)
    changed = _balanced(rng)
    source = old.copy()
    source[changed == 1] ^= rng.integers(2, size=32)
    history = _pairs(rng, 2)
    errors = rng.random((64, 2)) < 0.20
    future = _pairs(rng, 4)
    diagnostic = _pairs(rng, 1)
    offers = np.concatenate((history, diagnostic, future), axis=1)
    with db:
        db.execute("""CREATE TABLE policies (
            policy INTEGER PRIMARY KEY, old INTEGER NOT NULL CHECK(old IN (0, 1)),
            changed INTEGER NOT NULL CHECK(changed IN (0, 1)),
            source INTEGER NOT NULL CHECK(source IN (0, 1) AND (changed OR source = old))
        )""")
        db.execute("""CREATE TABLE orders (
            policy INTEGER NOT NULL, step INTEGER NOT NULL,
            a INTEGER NOT NULL CHECK(a BETWEEN 0 AND 7),
            b INTEGER NOT NULL CHECK(b BETWEEN 0 AND 7 AND b != a),
            error INTEGER NOT NULL CHECK(error IN (0, 1) AND (step < 2 OR error = 0)),
            PRIMARY KEY (policy, step)
        ) WITHOUT ROWID""")
        db.executemany(
            "INSERT INTO policies VALUES (?, ?, ?, ?)",
            (
                (i, *row)
                for i, row in enumerate(
                    np.column_stack((old, changed, source)).tolist()
                )
            ),
        )
        db.executemany(
            "INSERT INTO orders VALUES (?, ?, ?, ?, ?)",
            (
                (i, j, a, b, int(errors[i, j]) if j < 2 else 0)
                for i, rows in enumerate(offers.tolist())
                for j, (a, b) in enumerate(rows)
            ),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Could not seal locker service")


def _select(changed, disagree, ties):
    """Freeze all three allocations before observing any new source evidence."""
    rng = _rng(ties)
    calls = np.zeros((3, 64), dtype=np.int64)
    for start in range(0, 64, 8):
        order = start + rng.permutation(8)
        for arm, priority in enumerate((changed | disagree, disagree)):
            first = priority[order].astype(bool)
            ranked = np.concatenate((order[first], order[~first]))
            calls[arm, ranked[:3]] = 1
        calls[2, order[:3]] = 1
    return calls


def inputs(seed=SEED, ties=TIES):
    """Return choices in change-or-conflict, conflict-only and random order."""
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed)
        histories = np.asarray(db.execute(_HISTORY).fetchall(), dtype=np.int64).reshape(
            64, 2, 3
        )
        changed = np.asarray(db.execute(_CHANGED).fetchall(), dtype=np.int64).ravel()
        implied = histories[..., 2] == histories[..., 1]
        calls = _select(changed, implied[:, 0] != implied[:, 1], ties)
        choice = np.tile(implied[:, 0], (3, 1)).astype(np.int64)
        probe = np.full((3, 64, 3), -1, dtype=np.int64)
        for arm, policy in np.argwhere(calls).tolist():
            row = db.execute(_PROBE, (policy,)).fetchone()
            if row is None:
                raise RuntimeError("Missing diagnostic order")
            probe[arm, policy] = row
            choice[arm, policy] = row[2] == row[1]
        future = np.asarray(db.execute(_FUTURE).fetchall(), dtype=np.int64).reshape(
            64, 4, 2
        )
    return {
        "histories": histories,
        "changed": changed,
        "future": future,
        "probe": probe,
        "calls": calls,
        "choice": choice,
    }


def labels(seed=SEED):
    """Retrieve the clean policy and future assignments only after choices lock."""
    with closing(sqlite3.connect(":memory:")) as db:
        _install(db, seed)
        rows = np.asarray(db.execute(_SCORE).fetchall(), dtype=np.int64).reshape(
            64, 4, 3
        )
    return {
        "source": rows[:, 0, 1].copy(),
        "target": rows[..., 2].copy(),
        "old": rows[:, 0, 0].copy(),
    }
