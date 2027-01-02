"""Two-hop policy lookup with an actual SQLite WAL snapshot and a live reader."""

import sqlite3
from contextlib import ExitStack, closing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np


def _bits(values):
    bits = np.asarray(values)
    if bits.shape != (32,) or not np.isin(bits, (0, 1)).all():
        raise ValueError("Expected one bit for each of 32 policies")
    return bits.astype(int)


class Service:
    """Publish two revisions per stage and keep the first visible to one reader."""

    def __init__(self, codes, old):
        codes = np.asarray(codes)
        if codes.shape != (32, 2) or np.unique(codes).size != 64:
            raise ValueError("Expected 64 distinct intermediate codes in 32 pairs")
        self._routes = [(i, x, str(codes[i, x])) for i, x in np.ndindex(32, 2)]
        self._old = _bits(old)
        self._stack = None
        self._ready = False

    def __enter__(self):
        if self._stack is not None:
            raise RuntimeError("Service already open")
        with ExitStack() as stack:
            path = Path(stack.enter_context(TemporaryDirectory())) / "service.sqlite"

            def connect():
                return stack.enter_context(
                    closing(sqlite3.connect(path, isolation_level=None))
                )

            self._live = connect()
            if self._live.execute("PRAGMA journal_mode=WAL").fetchone() != ("wal",):
                raise RuntimeError("SQLite WAL mode unavailable")
            self._live.executescript(
                """
                CREATE TABLE routes (
                    site INTEGER, input INTEGER, code TEXT UNIQUE NOT NULL,
                    PRIMARY KEY(site, input)
                );
                CREATE TABLE actions (
                    code TEXT PRIMARY KEY, action INTEGER NOT NULL CHECK(action IN (0,1))
                );
                """
            )
            with self._live:
                self._live.execute("BEGIN")
                self._live.executemany(
                    "INSERT INTO routes VALUES (?,?,?)", self._routes
                )
            self._stale = connect()
            self._stale.execute("PRAGMA query_only=ON")
            self._stack = stack.pop_all()
        return self

    def __exit__(self, exc_type, exc, traceback):
        self._ready = False
        stack, self._stack = self._stack, None
        stack.close()

    def _publish(self, positive):
        rows = [(code, int(positive[i]) ^ (1 - x)) for i, x, code in self._routes]
        with self._live:
            self._live.execute("BEGIN")
            self._live.executemany("INSERT OR REPLACE INTO actions VALUES (?,?)", rows)

    def stage(self, change):
        """Pin the inverted revision before committing the requested revision."""
        if self._stack is None:
            raise RuntimeError("Open the service before staging")
        change = _bits(change)
        self._ready = False
        self._stale.rollback()
        self._publish(1 - self._old)
        self._stale.execute("BEGIN")
        # A deferred BEGIN alone does not establish a read snapshot.
        self._stale.execute("SELECT count(*) FROM actions").fetchone()
        self._publish(self._old ^ change)
        self._ready = True

    def observe(self, sites, fresh=False):
        """Read positive-input actions in one join, preserving order and duplicates."""
        if not self._ready:
            raise RuntimeError("Stage a revision before observing")
        sites = np.asarray(sites)
        if sites.ndim != 1 or (sites.size and sites.dtype.kind not in "iu"):
            raise ValueError("Expected a vector of integer sites")
        if not sites.size:
            return []
        if np.any((sites < 0) | (sites >= 32)):
            raise ValueError("Site outside the policy table")
        ids = sites.tolist()
        db = self._live if fresh else self._stale
        sql = (
            "SELECT site, action FROM routes JOIN actions USING(code) "
            "WHERE input=1 AND site IN (" + ",".join("?" for _ in ids) + ")"
        )
        by_site = dict(db.execute(sql, ids))
        return [by_site[i] for i in ids]
