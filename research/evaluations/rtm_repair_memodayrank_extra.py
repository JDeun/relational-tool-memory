"""R8571. Hold previous fit and training receipts fixed, generate new orders."""

import sqlite3

import numpy as np
import rtm_repair_memodayrank_data as data
from rtm_repair_memodaycontext_sql import candidates, generate


def report():
    old = data.prior.read(8564)
    out = {k: v for k, v in old.items() if k.startswith("train")}
    ledger = generate(857002, 32)
    out.update({"test_" + k: v for k, v in ledger.items()})
    out["test"] = candidates(ledger, ledger["observed"])
    out["wrong"] = candidates(ledger, ledger["changed"])
    out["restored"] = candidates(ledger, ledger["observed"].copy())
    np.testing.assert_array_equal(out["test"], out["restored"])
    if (out["wrong"][:, 1] == out["test"][:, 1]).any():
        raise ValueError("Ineffective diagnostic correction")
    for j, name in enumerate(data.MODELS):
        raw = data.prior.read(8565 + j)
        prefix = name + "_"
        out.update(
            {
                prefix + k: v
                for k, v in raw.items()
                if k.startswith(("s0_", "s1_", "s2_"))
            }
        )
    return {
        "run": 8571,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (8564, 8565, 8566, 8570)],
        "sqlite": sqlite3.sqlite_version,
        "seed": 857002,
        "selects": 64,
        "layout": "Frozen prior weights and training data. New test orders including two observed responses, changed and corrected receipts.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8571, "extra"), *report())
