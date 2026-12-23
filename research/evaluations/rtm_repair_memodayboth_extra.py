"""R8642. Reuse frozen rank direction and date writer, with fresh two-query orders."""

import sqlite3

import numpy as np
import rtm_repair_memodayboth_data as data
from rtm_repair_memodaycontext_sql import candidates, generate


def report():
    old = data.old.prior.read(8624)
    out = {
        name + "_" + key: old[name + "_" + key]
        for name in data.MODELS
        for key in ("learned", "internal_v", "orientation")
    }

    tr = np.arange(256)
    first, second = (tr // 4) % 2, (tr // 2) % 2
    out["label"] = 1 - 2 * np.where(tr % 2, second, first)
    ledger = generate(864102, 32)
    out.update({"test_" + k: v for k, v in ledger.items()})
    for key, obs in (
        ("test", "observed"),
        ("wrong", "changed"),
        ("restored", "observed"),
    ):
        out[key] = candidates(ledger, ledger[obs])
    return {
        "run": 8642,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8624, 8641)],
        "seed": 864102,
        "sqlite": sqlite3.sqlite_version,
        "selects": 64,
        "layout": "Frozen rank, writer and orientation, training source labels. Dated receipts remain outside the cache.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8642, "extra"), *report())
