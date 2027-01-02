"""Prepare uncached requests using three indexed reads of frozen SQL receipts."""

import sqlite3

import numpy as np

_CALIBRATE = """SELECT b.d0, b.d1, p.d0, p.d1
                FROM baseline b JOIN probe p ON p.account = b.account
                WHERE b.account = ?"""
_CURRENT = "SELECT d0, d1 FROM current_receipt WHERE order_id = ?"
_EPISODE = """SELECT carrier, warehouse, promise, standard, delivered
              FROM archive WHERE notice = ? AND account = ?"""


def _codes(ep, name, shape, limit=8):
    x = np.asarray(ep[name])
    if x.shape != shape or x.dtype.kind not in "iu" or np.any((x < 0) | (x >= limit)):
        raise ValueError(f"Invalid {name} codes")
    return x.astype(np.int64, copy=False)


def _indices(x, limit):
    ids = np.asarray(x)
    if ids.ndim != 1 or (
        ids.size and (ids.dtype.kind not in "iu" or np.any((ids < 0) | (ids >= limit)))
    ):
        raise ValueError("Expected a vector of valid indices")
    return ids.astype(np.int64, copy=False)


def _install(db, base, probe, current, flags, dates, day):
    with db:
        for table, key, rows in (
            ("baseline", "account", base),
            ("probe", "account", probe),
            ("current_receipt", "order_id", current.reshape(128, 2)),
        ):
            db.execute(
                f"CREATE TABLE {table} ({key} INTEGER PRIMARY KEY, d0 INTEGER NOT NULL, d1 INTEGER NOT NULL)"
            )
            db.executemany(
                f"INSERT INTO {table} VALUES (?, ?, ?)",
                ((i, *row) for i, row in enumerate(rows.tolist())),
            )
        db.execute("""CREATE TABLE archive (
            notice INTEGER, account INTEGER, carrier INTEGER NOT NULL,
            warehouse INTEGER NOT NULL, promise INTEGER NOT NULL,
            standard INTEGER NOT NULL, delivered INTEGER NOT NULL,
            PRIMARY KEY (notice, account)) WITHOUT ROWID""")
        records = np.concatenate((flags, dates, day[..., None]), axis=-1)
        db.executemany(
            "INSERT INTO archive VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                (i, j, *row)
                for i, group in enumerate(records.tolist())
                for j, row in enumerate(group)
            ),
        )
    db.execute("PRAGMA query_only = ON")
    if db.execute("PRAGMA query_only").fetchone() != (1,):
        raise RuntimeError("Could not seal the receipt database")


class Front:
    """Snapshot receipts once, then read all three records anew for each request."""

    def __init__(self, public, ep):
        texts = np.asarray(public["test"])
        if texts.shape != (256,) or not all(isinstance(s, str) for s in texts):
            raise ValueError("Expected 256 raw notices")
        self.texts = texts.tolist()
        self.dates = _codes(ep, "dates", (32, 2)).copy()
        base = _codes(ep, "base", (32, 2))
        probe = _codes(ep, "newProbe", (32, 2))
        current = _codes(ep, "current", (32, 4, 2))
        flags = _codes(ep, "histFlags", (256, 32, 2), 2)
        dates = _codes(ep, "histDates", (256, 32, 2))
        day = _codes(ep, "histDay", (256, 32))
        if np.any((base != probe).sum(axis=1) != 1):
            raise ValueError("A carrier probe must change exactly one channel")
        if np.any(self.dates[:, 0] == self.dates[:, 1]):
            raise ValueError("Current dates must be distinct")
        if np.any((dates == day[..., None]).sum(axis=-1) != 1):
            raise ValueError("Archived day must match exactly one candidate")
        self.calls = 0
        self.db = sqlite3.connect(":memory:")
        try:
            _install(self.db, base, probe, current, flags, dates, day)
        except Exception:
            self.close()
            raise

    def __enter__(self):
        return self

    def close(self):
        self.db.close()

    def __exit__(self, *exc):
        self.close()

    def _read(self, query, args):
        row = self.db.execute(query, args).fetchone()
        self.calls += 1
        if row is None:
            raise RuntimeError("Missing receipt")
        return row

    def fetch(self, ids, orders):
        """Return raw text, episode-adjusted signs, and the offered current dates."""
        ids, orders = _indices(ids, 256), _indices(orders, 128)
        if ids.size != orders.size:
            raise ValueError("Mismatched request counts")
        texts = []
        signs = np.empty((len(ids), 2), dtype=np.int64)
        for i, (notice, order) in enumerate(
            zip(ids.tolist(), orders.tolist(), strict=True)
        ):
            account = order // 4
            texts.append(self.texts[notice])
            b0, b1, p0, p1 = self._read(_CALIBRATE, (account,))
            d0, d1 = self._read(_CURRENT, (order,))
            carrier, warehouse, promise, standard, day = self._read(
                _EPISODE, (notice, account)
            )
            # The carrier-only intervention locates the responding channel.
            if p0 != b0 and p1 == b1:
                changes = (d0 != b0, d1 != b1)
            else:
                changes = (d1 != b1, d0 != b0)
            # An earlier standard delivery reverses both signs. Each archived
            # feature then reverses only its own sign when it had changed.
            prior = int(day == promise) - int(day == standard)
            signs[i, 0] = prior if changes[0] == carrier else -prior
            signs[i, 1] = prior if changes[1] == warehouse else -prior
        return texts, signs, self.dates[orders // 4]
