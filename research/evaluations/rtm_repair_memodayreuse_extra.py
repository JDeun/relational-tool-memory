"""R8554. Recover two candidate days from each updated pair of SQL responses."""

import sqlite3

import numpy as np
import rtm_repair_memodayprofile_data as prior
import rtm_repair_memodayreuse_data as data
from rtm_repair_memodaycontext_sql import candidates, generate


def report():
    ledger = generate(855302, 32)
    clean = candidates(ledger, ledger["observed"])
    wrong = candidates(ledger, ledger["changed"])
    if (clean[:, 1] == wrong[:, 1]).any() or (clean[:, 0] != wrong[:, 0]).any():
        raise ValueError("Counterfactual should only change supplier day")
    out = prior.read(8547).copy()
    out.update({"test_" + k: v for k, v in ledger.items()})
    out["versions"] = np.stack(
        [clean, wrong, candidates(ledger, ledger["observed"].copy())]
    )
    return {
        "run": 8554,
        "registration": data.REG,
        "sources": [data.PINS[8547], data.PINS[8553]],
        "sqlite": sqlite3.sqlite_version,
        "selects": 64,
        "seed": 855302,
        "layout": "Frozen readers, new orders and 64 SQL observations. Candidate pairs in original, erroneous and restored versions. No target labels.",
    }, out


if __name__ == "__main__":
    data.io.save(data.file(8554, "extra"), *report())
