"""R9423. Paired Python restarts varying only the distinct-address check."""

import platform
import sqlite3
import subprocess
import sys
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaycompact_measure as live
import rtm_repair_memodayrestart_measure as prior
from rtm_prefix_locks import PINS

REG = "3e3c8105d207bad1459b783def58aa439e714b6e"
NAMES = ["measure", "score", "verify"]


def file(n, label):
    if n not in range(9423, 9426) or label != NAMES[n - 9423]:
        raise ValueError("Unknown distinct stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydistinct-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9423]), PINS[n])


def run(p, variant):
    loaded = []

    def timer(fn, *args):
        if not args[-1]:
            return live.timed(fn, *args)
        before = "numpy.ma" in sys.modules
        result = live.timed(partial(fn, use_set=bool(variant)), *args)
        loaded.append((before, "numpy.ma" in sys.modules))
        return result

    return prior.run(p, timer=timer) | {
        "loaded": np.asarray(loaded),
        "variant": np.asarray(variant),
    }


def main(root):
    dest = root / file(9423, "measure").name
    if dest.exists() or dest.with_suffix(".npz").exists():
        raise FileExistsError(dest)
    sequence = np.random.default_rng(942301).permutation(np.arange(32) % 2)
    parts = [[], []]
    with TemporaryDirectory() as folder:
        for p, first in enumerate(sequence):
            for variant in (first, 1 - first):
                path = Path(folder) / f"{p}-{variant}.npz"
                subprocess.run(
                    [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        str(p),
                        str(variant),
                        str(path),
                    ],
                    check=True,
                )
                with np.load(path, allow_pickle=False) as saved:
                    parts[variant].append(dict(saved))
    raw = {
        k: np.stack([[item[k] for item in group] for group in parts])
        for k in parts[0][0]
    }
    raw["sequence"] = sequence
    io.save(
        dest,
        {
            "run": 9423,
            "registration": REG,
            "sources": [PINS[9416], PINS[9417], PINS[9420]],
            "seed": 942301,
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "First axis np.unique or Python set, then paired group and history. Independent Python interpreter per arm and group. Preparation, SQL trace and timing as R9420. Loaded is numpy.ma presence just before and after compact preparation. Sequence records which variant ran first.",
        },
        raw,
    )


if __name__ == "__main__":
    if len(sys.argv) == 5 and sys.argv[1] == "--worker":
        data = run(int(sys.argv[2]), int(sys.argv[3]))
        with Path(sys.argv[4]).open("xb") as f:
            np.savez(f, **data)
    else:
        main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
