"""R8519. Freeze the two public receipts and both conflicting candidates per order."""

import sqlite3

import numpy as np
import rtm_repair_memodaycontext_data as data
from rtm_repair_memodaycontext_sql import candidates, generate


def report():
    train, test = generate(851801, 32), generate(851802, 32)
    d = {
        k + "_" + name: arr
        for k, rows in (("train", train), ("test", test))
        for name, arr in rows.items()
    }
    d["train"] = candidates(train, train["observed"])
    d["test"] = candidates(test, test["observed"])
    # Corrupt a stored reply, then put the original evidence back and rebind.
    recorded = test["observed"].copy()
    recorded[:] = test["changed"]
    d["wrong"] = candidates(test, recorded)
    recorded[:] = test["observed"]
    d["restored"] = candidates(test, recorded)
    np.testing.assert_array_equal(d["test"], d["restored"])
    if (d["wrong"][:, 1] == d["test"][:, 1]).any():
        raise ValueError("Ineffective correction challenge")
    j = np.arange(len(data.read(8518)["trainPrompts"]))
    d["trainY"] = d["train"][:, (j // 2 % 2) ^ (j % 2)].T.copy()
    return {
        "run": 8519,
        "registration": data.REG,
        "sources": [data.PINS[8518]],
        "sqlite": sqlite3.sqlite_version,
        "seeds": [851801, 851802],
        "selects": [64, 64],
        "layout": "Each order has two diagnostic reads. All prompts share the same 32 test histories. Days are zero-based. Candidate columns: archived personal agreement, inferred regular day. Only training outcomes are supplied.",
    }, d


if __name__ == "__main__":
    data.io.save(data.file(8519, "extra"), *report())
