"""Closed-loop SQLite key migration. Only step() output goes to the policy."""

import random
import sqlite3

_RULE = {
    "C": "ON UPDATE CASCADE",
    "D": "ON UPDATE NO ACTION DEFERRABLE INITIALLY DEFERRED",
    "I": "ON UPDATE NO ACTION",
    "S": "ON UPDATE SET NULL",
}


class Migration:
    """One explicit transaction. Close it with finish() even on a timeout."""

    def __init__(self, mode: str, seed: int):
        if mode not in _RULE:
            raise ValueError("unknown update rule")
        rng = random.Random(seed)
        old, new, other = rng.sample(range(1, 1000), 3)
        children = rng.sample(range(1, 1000), rng.randint(1, 4) + 2)
        affected = children[:-2]
        self._old, self._new = old, new
        self._affected = tuple(affected)
        self._db = db = sqlite3.connect(":memory:", isolation_level=None)
        db.execute("PRAGMA foreign_keys=ON")
        if db.execute("PRAGMA foreign_keys").fetchone() != (1,):
            db.close()
            raise RuntimeError("SQLite foreign keys not enabled")
        db.execute(
            "CREATE TABLE parent(k INTEGER PRIMARY KEY, payload INTEGER NOT NULL)"
        )
        db.execute(
            "CREATE TABLE child(i INTEGER PRIMARY KEY, fk INTEGER REFERENCES parent(k) "
            + _RULE[mode]
            + ", payload INTEGER NOT NULL)"
        )
        db.executemany("INSERT INTO parent VALUES(?,?)", [(old, 1), (other, 2)])
        db.executemany(
            "INSERT INTO child VALUES(?,?,?)",
            [(i, old, j + 3) for j, i in enumerate(affected)]
            + [(children[-2], other, 7), (children[-1], None, 8)],
        )
        self._initial = self._snapshot()
        # Build the reference without using any result of a migration action.
        self._target = sorted([[new, 1], [other, 2]]) + sorted(
            [[i, new, j + 3] for j, i in enumerate(affected)]
            + [[children[-2], other, 7], [children[-1], 0, 8]]
        )
        marks = ",".join("?" for _ in affected)
        self._actions = {
            "R": ("UPDATE parent SET k=? WHERE k=?", (new, old)),
            "B": (
                "INSERT INTO parent SELECT ?,payload FROM parent WHERE k=?",
                (new, old),
            ),
            "M": (f"UPDATE child SET fk=? WHERE i IN ({marks})", (new, *affected)),
            "X": ("DELETE FROM parent WHERE k=?", (old,)),
            "K": ("COMMIT", ()),
        }
        self._committed = False
        self._writes = []
        self._probed = self._tried_commit = False
        db.execute("BEGIN")

    def _snapshot(self) -> list[list[int]]:
        """Parent pairs followed by child triples. SQL NULL is 0, outside key range."""
        return [
            list(row)
            for stmt in (
                "SELECT k,payload FROM parent ORDER BY k",
                "SELECT i,coalesce(fk,0),payload FROM child ORDER BY i",
            )
            for row in self._db.execute(stmt)
        ]

    def _unrelated(self, rows):
        return [
            row
            for row in rows
            if (
                row[0] not in (self._old, self._new)
                if len(row) == 2
                else row[0] not in self._affected
            )
        ]

    def step(self, action: str) -> str:
        if self._committed or not self._db.in_transaction:
            raise RuntimeError("migration transaction is not active")
        if action == "P":
            if self._probed or self._writes != ["R"] or self._tried_commit:
                raise ValueError("probe only once after a successful initial rename")
            self._probed = True
            (fk,) = self._db.execute(
                "SELECT fk FROM child WHERE i=?", (self._affected[0],)
            ).fetchone()
            return {self._new: "linked", self._old: "stale", None: "null"}[fk]
        if action not in self._actions:
            raise ValueError("unknown migration action")
        self._tried_commit |= action == "K"
        try:
            self._db.execute(*self._actions[action])
        except sqlite3.IntegrityError as err:
            if err.sqlite_errorcode != sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY:
                raise
            if not self._db.in_transaction:
                raise RuntimeError(
                    "constraint violation ended the transaction"
                ) from err
            return "error"
        if action == "K":
            self._committed = True
        else:
            self._writes.append(action)
        return "ok"

    def finish(self) -> dict:
        try:
            if not self._committed:
                self._db.execute("ROLLBACK")
            final = self._snapshot()
            return {
                "committed": self._committed,
                "success": self._committed and final == self._target,
                "preserved": self._unrelated(final) == self._unrelated(self._initial),
                "restored": None if self._committed else final == self._initial,
                "initial": self._initial,
                "target": self._target,
                "final": final,
            }
        finally:
            self._db.close()
