"""R9362. Reuse the four live SQL policies on independent histories."""

import platform
import sqlite3
import sys
from pathlib import Path

import rtm_repair_memodayconfidencelog_fit as m
from rtm_repair_memodayuniquereply_measure import measure


def main(dest):
    out = dest / m.file(9362, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9362,
            "registration": m.REG,
            "sources": [m.PINS[9361]],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "seeds": [936201, 936202, 936203],
            "layout": "Independent application of four fixed R9357 policies, 7 + 1 real SQL replies. Wall and CPU ns.",
        },
        measure(m.read(9361), seed=936201),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
