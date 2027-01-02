"""R9528. Fresh ledger interventions for the same candidate and direct controls."""

import sqlite3
import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodayledger_data as ledger
from rtm_prefix_locks import PINS
from rtm_repair_memodayledger_measure import measure

REG = "c81d9b5b07fe35a40d0687fe77528f7eb636c435"
NAMES = ("measure", "policy", "score", "transfer", "verify")
ARMS = (
    "graded",
    "hard",
    "off",
    "gradedX",
    "gradedZ",
    "avgX",
    "avgZ",
    "half",
    "reverse",
    "old",
)


def file(n, label):
    if n not in range(9528, 9533) or label != NAMES[n - 9528]:
        raise ValueError("Unexpected graded selection stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaygradegate-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9528]), PINS[n])


def main(dest):
    out = dest / file(9528, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank = ledger.twin.generate(ledger.history.read(9329)["route"], 952801)
    raw = measure(bank)
    if raw.keys() & bank.keys():
        raise RuntimeError("Duplicate arrays")
    io.save(
        out,
        {
            "run": 9528,
            "registration": REG,
            "sources": [PINS[9329]],
            "seed": 952801,
            "schedule_seed": 9501001,
            "arms": ledger.ARMS,
            "sqlite": sqlite3.sqlite_version,
            "layout": "Fresh shared-cache ledger histories and SQLite transcripts following R9510. Seven cache reads followed by one of four actions. Timing in wall and CPU ns.",
        },
        bank | raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
