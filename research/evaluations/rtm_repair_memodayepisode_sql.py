"""A separate archived SQL service with one prior outcome per notice and account."""

import sqlite3
from contextlib import closing

import numpy as np

_SHAPE = (256, 32)
_COUNT = 256 * 32

# The archived service alone interprets the canonical rule. Only the delivered
# day is returned, and no current order or account state is consulted.
_QUERY = """
SELECT CASE WHEN
       (CASE feature WHEN 0 THEN :carrier ELSE :warehouse END) = required
       THEN :promise ELSE :standard END
FROM policy WHERE notice = :notice
"""


def _observe(perm, flags, dates):
    outcome = np.empty(_SHAPE, dtype=np.int64)
    calls = 0
    with closing(sqlite3.connect(":memory:")) as db:
        with db:
            db.execute("""CREATE TABLE policy (
                notice INTEGER PRIMARY KEY,
                feature INTEGER NOT NULL CHECK(feature IN (0,1)),
                required INTEGER NOT NULL CHECK(required IN (0,1)))""")
            db.executemany(
                "INSERT INTO policy VALUES (?1, (?2 % 4) / 2, ?2 % 2)",
                enumerate(perm.tolist()),
            )
        db.execute("PRAGMA query_only = ON")
        if db.execute("PRAGMA query_only").fetchone() != (1,):
            raise RuntimeError("Could not seal prior service")
        for i, j in np.ndindex(_SHAPE):
            carrier, warehouse = flags[i, j].tolist()
            promise, standard = dates[i, j].tolist()
            row = db.execute(
                _QUERY,
                {
                    "notice": i,
                    "carrier": carrier,
                    "warehouse": warehouse,
                    "promise": promise,
                    "standard": standard,
                },
            ).fetchone()
            calls += 1
            if row is None or row[0] not in (promise, standard):
                raise RuntimeError("Missing or invalid historical response")
            outcome[i, j] = row[0]
    if calls != _COUNT:
        raise AssertionError("Expected one prior observation per order")
    return outcome, np.asarray(calls, dtype=np.int64)


def generate(seed, perm):
    """Draw historical status flags and distinct historical dates, then observe."""
    if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)):
        raise TypeError("Expected an integer seed")
    order = np.asarray(perm)
    if (
        order.shape != (256,)
        or order.dtype.kind not in "iu"
        or not np.array_equal(np.sort(order), np.arange(256))
    ):
        raise ValueError("Expected a permutation from displayed to canonical notices")
    rng = np.random.default_rng(seed)
    flags = rng.integers(2, size=(*_SHAPE, 2), dtype=np.int64)
    promise = rng.integers(8, size=_SHAPE, dtype=np.int64)
    standard = (promise + rng.integers(1, 8, size=_SHAPE, dtype=np.int64)) % 8
    dates = np.stack((promise, standard), axis=-1)
    outcome, calls = _observe(order, flags, dates)
    return {
        "histFlags": flags,
        "histDates": dates,
        "histDay": outcome,
        "histCalls": calls,
    }


def _read(ep, key, shape, stop):
    x = np.asarray(ep[key])
    if x.dtype != np.int64 or x.shape != shape or (x < 0).any() or (x >= stop).any():
        raise ValueError(f"Malformed archive field {key}")
    return x


def factors(ep, damage=False):
    """Combine only the recorded outcome and old signs, optionally damaging the record."""
    if not isinstance(damage, (bool, np.bool_)):
        raise TypeError("Expected a Boolean corruption switch")
    flags = _read(ep, "histFlags", (*_SHAPE, 2), 2)
    dates = _read(ep, "histDates", (*_SHAPE, 2), 8)
    day = _read(ep, "histDay", _SHAPE, 8)
    if _read(ep, "histCalls", (), _COUNT + 1).item() != _COUNT:
        raise ValueError("Incomplete archive")
    promise, standard = dates[..., 0], dates[..., 1]
    if (promise == standard).any() or not np.all((day == promise) | (day == standard)):
        raise ValueError("Each prior day must match exactly one candidate")
    if damage:
        day = np.where(day == promise, standard, promise)
    choice = np.where(day == promise, 1, -1)
    return choice[..., None] * (1 - 2 * flags)
