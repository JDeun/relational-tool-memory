"""Replay two independent archived receipts and an optional recheck of A."""

import sqlite3

import numpy as np
import rtm_repair_memodayfresh_front as fresh

_SECOND = """SELECT carrier, warehouse, promise, standard, delivered
             FROM second_receipt WHERE notice = ? AND account = ?"""
_CHECK = "SELECT delivered FROM recheck WHERE notice = ? AND account = ?"


def _install_extra(db, flags, offers, received, checked):
    with db:
        db.execute("""CREATE TABLE second_receipt (
            notice INTEGER, account INTEGER, carrier INTEGER NOT NULL,
            warehouse INTEGER NOT NULL, promise INTEGER NOT NULL,
            standard INTEGER NOT NULL, delivered INTEGER NOT NULL,
            PRIMARY KEY (notice, account)) WITHOUT ROWID""")
        records = np.concatenate((flags, offers, received[..., None]), axis=-1)
        db.executemany(
            "INSERT INTO second_receipt VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                (i, j, *row)
                for i, group in enumerate(records.tolist())
                for j, row in enumerate(group)
            ),
        )
        db.execute("""CREATE TABLE recheck (
            notice INTEGER, account INTEGER, delivered INTEGER NOT NULL,
            PRIMARY KEY (notice, account)) WITHOUT ROWID""")
        db.executemany(
            "INSERT INTO recheck VALUES (?, ?, ?)",
            ((i, j, int(checked[i, j])) for i, j in np.argwhere(checked >= 0).tolist()),
        )


class Front(fresh.Front):
    """Count every SELECT, including a separate count of optional rechecks."""

    def __init__(self, public, ep):
        texts = np.asarray(public["test"])
        if texts.shape != (256,) or not all(isinstance(s, str) for s in texts):
            raise ValueError("Expected 256 raw notices")
        self.texts = texts.tolist()
        self.dates = fresh._codes(ep, "dates", (32, 2)).copy()
        base = fresh._codes(ep, "base", (32, 2))
        probe = fresh._codes(ep, "newProbe", (32, 2))
        current = fresh._codes(ep, "current", (32, 4, 2))
        flags = fresh._codes(ep, "flags", (2, 256, 32, 2), 2)
        offers = fresh._codes(ep, "offers", (2, 256, 32, 2))
        received = fresh._codes(ep, "received", (2, 256, 32))
        checked = np.asarray(ep["checked"])
        coupled = np.asarray(ep["coupled"])
        if np.any((base != probe).sum(1) != 1):
            raise ValueError("Carrier probe must change one channel")
        if np.any(self.dates[:, 0] == self.dates[:, 1]):
            raise ValueError("Current dates must be distinct")
        if np.any((offers == received[..., None]).sum(-1) != 1):
            raise ValueError("Each receipt must match exactly one candidate")
        if (
            checked.shape != (256, 32)
            or checked.dtype.kind != "i"
            or not np.all((checked == -1) | (offers[0] == checked[..., None]).any(-1))
        ):
            raise ValueError("Invalid A rechecks")
        if coupled.shape != (256, 32) or coupled.dtype != bool:
            raise ValueError("Invalid coupling decisions")
        self._available = checked >= 0
        self._coupled = coupled.copy()
        self.calls = self.rechecks = 0
        self.db = sqlite3.connect(":memory:")
        try:
            _install_extra(self.db, flags[1], offers[1], received[1], checked)
            # The shared installer seals all tables after loading A and live data.
            fresh._install(
                self.db, base, probe, current, flags[0], offers[0], received[0]
            )
        except Exception:
            self.close()
            raise

    def fetch(self, ids, orders, *, damaged=False):
        """Read the original evidence afresh before any virtual correction."""
        ids, orders = fresh._indices(ids, 256), fresh._indices(orders, 128)
        if ids.size != orders.size or not isinstance(damaged, (bool, np.bool_)):
            raise ValueError("Expected matching requests and a Boolean damage switch")
        texts = []
        signs = np.empty((len(ids), 2), dtype=np.int64)
        for j, (notice, order) in enumerate(
            zip(ids.tolist(), orders.tolist(), strict=True)
        ):
            texts.append(self.texts[notice])
            account = order // 4
            key = notice, account
            b0, b1, p0, p1 = self._read(fresh._CALIBRATE, (account,))
            d0, d1 = self._read(fresh._CURRENT, (order,))
            ac, aw, ap, ast, a = self._read(fresh._EPISODE, key)
            bc, bw, bp, bst, b = self._read(_SECOND, key)
            if self._available[key]:
                (reply,) = self._read(_CHECK, key)
                self.rechecks += 1
                if reply != a and self._coupled[key]:
                    b = bp + bst - b
                a = reply
            if damaged:
                a, b = ap + ast - a, bp + bst - b

            if p0 != b0 and p1 == b1:
                carrier, warehouse = d0 != b0, d1 != b1
            else:
                carrier, warehouse = d1 != b1, d0 != b0
            # Compare the two candidate signs with their observed current flags.
            sa, sb = (1 if a == ap else -1), (1 if b == bp else -1)
            a0, a1 = (sa if ac == carrier else -sa), (sa if aw == warehouse else -sa)
            b0, b1 = (sb if bc == carrier else -sb), (sb if bw == warehouse else -sb)
            signs[j] = (b0, b1) if a0 != a1 and b0 == b1 else (a0, a1)
        return texts, signs, self.dates[orders // 4]
