"""R9295. Repeat the corroboration comparison with disjoint history streams."""

import platform
import sqlite3
import sys
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayconfirmfield_measure as base
from rtm_prefix_locks import PINS

REG = "f88d744b7f6a3cb268cc878bd593d56509fc495e"
NAMES = ("measure", "score", "verify")


def file(n, label):
    if n not in range(9295, 9298) or label != NAMES[n - 9295]:
        raise ValueError("Unknown seed audit stage")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayfieldseeds-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9295]), PINS[n])


def streams():
    indices = np.arange(256, dtype=np.int64)
    numbers = 3000 + indices + (indices // 64) * 336
    seeds = numbers[:, None] + np.array([9275000, 9275100, 9275200])
    if np.unique(seeds).size != 768 or seeds.min() <= 9277055:
        raise ValueError("Overlapping history streams")
    return seeds


def main(dest):
    out = dest / file(9295, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    seeds = streams()
    raw = base.measure(
        base.prev.base.focus.read(9267),
        count=256,
        offset=3000,
        seed=929504,
        block_gap=336,
    )
    raw["streams"] = seeds
    io.save(
        out,
        {
            "run": 9295,
            "registration": REG,
            "sources": [PINS[9267]],
            "arms": base.ARMS,
            "regimes": base.prev.REGIMES,
            "seed": 929504,
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "Four blocks with distinct history, trial and tie seeds. Live 16+4 probes per policy. Same five policies and loss limits as R9286.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
