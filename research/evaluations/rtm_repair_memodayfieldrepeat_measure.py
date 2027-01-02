"""R9286. Repeat the registered trust threshold in four fresh blocks."""

import platform
import sqlite3
import sys
from pathlib import Path

import rtm_regex_alert as io
import rtm_repair_memodayconfirmfield_measure as base
from rtm_prefix_locks import PINS

REG = "24d921eb81a5f2fed5f95729633453cff3454757"
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9286, 9289) or label != NAMES[n - 9286]:
        raise ValueError("Unknown replication stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfieldrepeat-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9286]), PINS[n])


def main(dest):
    out = dest / file(9286, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    raw = base.measure(
        base.prev.base.focus.read(9267), count=256, offset=1600, seed=928604
    )
    io.save(
        out,
        {
            "run": 9286,
            "registration": REG,
            "sources": [PINS[9267]],
            "arms": base.ARMS,
            "regimes": base.prev.REGIMES,
            "seeds": [9276600, 9276700, 9276800, 928604],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "R9280 procedure with 256 new histories, contiguous blocks of 64. Each arm independently asks 16+4 live probes.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
