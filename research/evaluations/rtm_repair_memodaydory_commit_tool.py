"""Isolated SQLite statement and commit probes with independently set constraints."""

import sqlite3
from contextlib import closing
from numbers import Integral

# Each operation specifies missing parent, negative amount, reused key and repair.
_PROBES = (
    (True, False, False, False),
    (True, False, False, False),
    (False, True, False, False),
    (False, False, True, False),
    (True, True, False, False),
)
_TARGETS = (
    (True, False, False, True),
    (True, True, False, False),
    (False, True, False, False),
    (True, False, True, False),
    (False, True, True, False),
    (True, False, False, False),
    (True, True, False, True),
    (False, False, True, False),
)
_INSERT = "INSERT INTO child(id, ref, parent_id, amount) VALUES (?, ?, ?, ?)"


def _index(x):
    if not isinstance(x, Integral) or isinstance(x, bool) or x < 0:
        raise ValueError("Expected a nonnegative integer")
    return int(x)


def _setup(db, profile):
    if not isinstance(profile, tuple) or len(profile) != 3:
        raise ValueError("Expected three SQLite settings")
    f, c, u = map(_index, profile)
    if f > 2 or c > 1 or u > 1:
        raise ValueError("Invalid SQLite settings")
    db.execute("PRAGMA foreign_keys = ON" if f else "PRAGMA foreign_keys = OFF")
    db.execute(
        "PRAGMA ignore_check_constraints = ON"
        if c
        else "PRAGMA ignore_check_constraints = OFF"
    )
    if db.execute("PRAGMA foreign_keys").fetchone() != (int(f != 0),) or db.execute(
        "PRAGMA ignore_check_constraints"
    ).fetchone() != (c,):
        raise RuntimeError("SQLite did not apply the requested settings")
    timing = "DEFERRED" if f == 2 else "IMMEDIATE"
    conflict = "IGNORE" if u else "ABORT"
    db.execute("CREATE TABLE parent(id TEXT PRIMARY KEY)")
    db.execute(
        f"""CREATE TABLE child(
            id TEXT PRIMARY KEY,
            ref TEXT NOT NULL UNIQUE ON CONFLICT {conflict},
            parent_id TEXT NOT NULL REFERENCES parent(id) DEFERRABLE INITIALLY {timing},
            amount INTEGER NOT NULL CHECK(amount > 0)
        )"""
    )
    db.execute("INSERT INTO parent VALUES ('present')")
    db.execute(_INSERT, ("initial", "used", "present", 1))


def _run(profile, j, salt, *, batch):
    j, salt = _index(j), _index(salt)
    plans = _TARGETS if batch else _PROBES
    if j >= len(plans):
        raise ValueError("Unknown operation")
    orphan, negative, duplicate, repair = plans[j]
    tag = f"{'batch' if batch else 'probe'}-{j}-{salt:x}"
    parent = f"missing-{tag}" if orphan else "present"
    ref = "used" if duplicate else f"new-{tag}"
    with closing(sqlite3.connect(":memory:", isolation_level=None)) as db:
        _setup(db, profile)
        db.execute("BEGIN")
        try:
            if batch:
                db.execute(_INSERT, (f"first-{tag}", f"fresh-{tag}", "present", 2))
            try:
                db.execute(_INSERT, (tag, ref, parent, -1 if negative else 1))
            except sqlite3.IntegrityError as exc:
                if (
                    (
                        orphan
                        and exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY
                    )
                    or (
                        negative
                        and exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_CHECK
                    )
                    or (
                        duplicate
                        and exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_UNIQUE
                    )
                ):
                    return False
                raise
            if repair:
                db.execute("INSERT INTO parent VALUES (?)", (parent,))
            if batch or j in (1, 4):
                try:
                    db.execute("COMMIT")
                except sqlite3.IntegrityError as exc:
                    if (
                        orphan
                        and not repair
                        and exc.sqlite_errorcode == sqlite3.SQLITE_CONSTRAINT_FOREIGNKEY
                    ):
                        return False
                    raise
            # An ignored duplicate is still an accepted statement.
            return True
        finally:
            if db.in_transaction:
                db.execute("ROLLBACK")


def probe(profile, j, salt) -> bool:
    """Observe statement acceptance, except for the two commit probes."""
    return _run(profile, j, salt, batch=False)


def target(profile, j, salt) -> bool:
    """Observe whether a complete two-insert transaction can commit."""
    return _run(profile, j, salt, batch=True)
