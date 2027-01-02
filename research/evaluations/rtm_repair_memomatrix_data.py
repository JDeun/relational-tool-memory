"""Local SQLite delivery lookup experiment with isolated current-account grading.

A lookup fixes one account and SKU and batches the n independent stores.
Public capture performs 40 SELECTs (32 reference and eight archived), returning
40n lead times. Simulation adds eight SELECTs per current fork, returning 8n
training or 32n matched grading values. All IDs and day offsets are zero-based.
"""

import sqlite3
from contextlib import closing
from operator import index

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS

_PUBLIC = """
SELECT CASE ?
           WHEN 0 THEN p0 WHEN 1 THEN p1 WHEN 2 THEN p2 WHEN 3 THEN p3
           WHEN 4 THEN archived
       END
FROM history WHERE sku = ? ORDER BY store
"""
_CURRENT = """
SELECT CASE
           WHEN h.archived != h.original AND ((c.flags >> h.sku) & 1) = 1
               THEN h.archived
           ELSE CASE c.provider
               WHEN 0 THEN h.p0 WHEN 1 THEN h.p1 WHEN 2 THEN h.p2 WHEN 3 THEN h.p3
           END
       END
FROM history AS h JOIN current_account AS c ON c.store = h.store
WHERE c.fork = ? AND h.sku = ? ORDER BY h.store
"""


def _lookup(db, sql, account, n):
    """Run a separate parameterized intervention for each SKU."""
    out = np.empty((n, 8), dtype=np.int64)
    for sku in range(8):
        rows = db.execute(sql, (account, sku))
        out[:, sku] = np.fromiter((row[0] for row in rows), dtype=np.int64, count=n)
    return out


def _history(db, rng, n):
    """Install reference catalogs and prior exceptions, then read the public views."""
    catalog = rng.integers(4, size=(n, 4, 8), dtype=np.int64)
    b = rng.integers(4, size=n, dtype=np.int64)
    exceptional = rng.integers(4, size=(n, 8)) == 0
    shift = np.where(exceptional, rng.integers(1, 4, size=(n, 8)), 0)
    db.executescript("""
        CREATE TABLE offers (
            sku INTEGER, store INTEGER, p0 INTEGER, p1 INTEGER, p2 INTEGER, p3 INTEGER,
            previous INTEGER, shift INTEGER, PRIMARY KEY (sku, store)
        ) WITHOUT ROWID;
        CREATE VIEW original_offer AS
            SELECT *, CASE previous
                WHEN 0 THEN p0 WHEN 1 THEN p1 WHEN 2 THEN p2 WHEN 3 THEN p3
            END AS original FROM offers;
        CREATE VIEW history AS
            SELECT *, (original + shift) % 4 AS archived FROM original_offer;
    """)
    stores = np.arange(n)
    for sku in range(8):
        rows = np.column_stack((stores, catalog[:, :, sku], b, shift[:, sku]))
        db.executemany(
            "INSERT INTO offers VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            ((sku, *record) for record in rows.tolist()),
        )
    a = np.stack([_lookup(db, _PUBLIC, provider, n) for provider in range(4)], axis=1)
    h = _lookup(db, _PUBLIC, 4, n)
    return a, h, b


def _current(db, rng, b, matched):
    """Create the current account only for training or grading."""
    n = len(b)
    switched = (b + rng.integers(1, 4, size=n, dtype=np.int64)) % 4
    if matched:
        d = np.column_stack((b, b, switched, switched))
        retain = np.broadcast_to(
            np.array([0, 1, 0, 1], dtype=np.int64)[:, None], (n, 4, 8)
        ).copy()
    else:
        stable = rng.integers(2, size=n) == 1
        d = np.where(stable, b, switched)[:, None]
        retain = rng.integers(2, size=(n, 1, 8), dtype=np.int64)

    db.execute("""
        CREATE TABLE current_account (
            fork INTEGER, store INTEGER, provider INTEGER, flags INTEGER,
            PRIMARY KEY (fork, store)
        ) WITHOUT ROWID
    """)
    masks = retain @ (1 << np.arange(8))
    y = np.empty_like(retain)
    for fork in range(d.shape[1]):
        rows = np.column_stack((np.arange(n), d[:, fork], masks[:, fork]))
        db.executemany(
            "INSERT INTO current_account VALUES (?, ?, ?, ?)",
            ((fork, *record) for record in rows.tolist()),
        )
        y[:, fork] = _lookup(db, _CURRENT, fork, n)
    return y, d, retain


def public(seed: int, n: int):
    """Capture public inputs only. No current-account table or query is created."""
    rng = np.random.Generator(np.random.PCG64(index(seed)))
    with closing(sqlite3.connect(":memory:")) as db:
        a, h, _ = _history(db, rng, index(n))
    return a, h


def simulate(seed: int, n: int, matched: bool):
    """Return simulator data for training or grading, including private state.

    Matched forks use stable/revoke, stable/retain, switch/revoke, switch/retain.
    Only the public capture should be passed to an evaluation policy.
    """
    if not isinstance(matched, (bool, np.bool_)):
        raise TypeError("Expected a Boolean matched flag")
    rng = np.random.Generator(np.random.PCG64(index(seed)))
    with closing(sqlite3.connect(":memory:")) as db:
        a, h, b = _history(db, rng, index(n))
        y, d, retain = _current(db, rng, b, bool(matched))
    return {"a": a, "h": h, "y": y, "b": b, "d": d, "retain": retain}


REG = "f24c09d3f58f8c55a6de09745db86c3e96352ac4"
MODELS = ("qwen", "gemma")
NAMES = ("data", *MODELS, "policy", "score", "verify")


def file(n, label):
    if n not in range(8377, 8383) or label != NAMES[n - 8377]:
        raise ValueError("Unknown run")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memomatrix-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 8377]), PINS[n])


def report():
    train = simulate(837701, 8192, False)
    a, h = public(837702, 1024)
    english = [f"Shipping time for SKU {sku} in days?\nDays:" for sku in range(3, 9)]
    korean = [f"상품 {sku}의 배송에 걸리는 일수는?\n일수:" for sku in range(3, 9)]
    previous = io.ROOT / "rtm-autoresearch-8350-prefix-repair-memostill-data.json"
    general = io.load(previous, PINS[8350])["general"]
    if len(general) != 120:
        raise ValueError("Unexpected general control")
    return {
        "run": 8377,
        "registration": REG,
        "sources": [PINS[8350]],
        "seeds": [837701, 837702],
        "sqlite": sqlite3.sqlite_version,
        "layout": "8192 independent-retention training accounts and public records for 1024 new accounts. Zero-based codes. No current test result, assigned provider or exception flags.",
    }, {
        "trainA": train["a"],
        "trainH": train["h"],
        "trainY": train["y"][:, 0],
        "a": a,
        "h": h,
        "prompts": np.array(english + korean),
        "general": general,
    }


if __name__ == "__main__":
    io.save(file(8377, "data"), *report())
