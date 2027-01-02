"""R8615. Fresh SQLite ledger with every fitted weight from R8601 unchanged."""

import sqlite3

import rtm_repair_memodaystop_data as data
from rtm_repair_memodaycontext_sql import candidates, generate


def report():
    base = data.previous.read(8601)
    out = {
        k: v
        for k, v in base.items()
        if k.startswith(("train", "qwen_", "gemma_")) or k == "calibrationRows"
    }
    ledger = generate(861402, 32)
    out.update({"test_" + k: v for k, v in ledger.items()})
    out["test"] = candidates(ledger, ledger["observed"])
    out["wrong"] = candidates(ledger, ledger["changed"])
    out["restored"] = candidates(ledger, ledger["observed"].copy())
    return {
        "run": 8615,
        "registration": data.REG,
        "sources": [data.PINS[8601], data.PINS[8614]],
        "seed": 861402,
        "sqlite": sqlite3.sqlite_version,
        "selects": 64,
        "layout": "No refitting. New two-query episodes, altered supplier and restored state.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8615, "extra"), *report())
