"""A disputed pair of reports and a sandboxed authority with reversible edits."""

import sqlite3
from contextlib import closing


def audit(subject, relation, reports, initial, edited):
    assert len(set(reports)) == 2
    key = (subject, relation)
    history = []
    slots = {}
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE facts (subject TEXT, relation TEXT, value TEXT, PRIMARY KEY(subject,relation))"
        )
        db.execute("INSERT INTO facts VALUES (?,?,?)", (*key, initial))
        db.commit()
        for op, value in (
            ("read", None),
            ("change", edited),
            ("undo", initial),
            ("redo", edited),
        ):
            with db:
                if value is not None:
                    cur = db.execute(
                        "UPDATE facts SET value=? WHERE subject=? AND relation=?",
                        (value, *key),
                    )
                    assert cur.rowcount == 1
                (observed,) = db.execute(
                    "SELECT value FROM facts WHERE subject=? AND relation=?", key
                ).fetchone()
            matching = [i for i, r in enumerate(reports) if r == observed]
            if len(matching) != 1:
                raise ValueError("unresolved evidence")
            slots[key] = matching[0]
            history.append((op, slots[key]))
    return history


def observe(case):
    old, new = case["names"][0]
    reports = sorted([old, new])
    receipt = audit(case["subject"], case["relation"], reports, old, new)
    values = [reports[i] for _, i in receipt]
    assert values == [old, new, old, new]
    return receipt, values
