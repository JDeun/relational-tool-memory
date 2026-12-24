"""R9644. Independently seeded histories and freshly measured SQLite replies."""

import sqlite3
import sys
from pathlib import Path

import rtm_repair_memodaycausesafe_policy as m
import rtm_repair_memodayscalelog_data as source
import rtm_repair_memodaytwincache_data as twin
from rtm_repair_memodaytwincache_measure import measure


def main(dest):
    out = dest / m.file(9644, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank = twin.generate(source.read(9329)["route"], 964401)
    raw = measure(bank)
    if raw.keys() & bank.keys():
        raise ValueError("Duplicate arrays")
    raw.update(bank)
    m.io.save(
        out,
        {
            "run": 9644,
            "registration": m.REG,
            "sources": [m.PINS[9329]],
            "policies": twin.POLICIES,
            "sqlite": sqlite3.sqlite_version,
            "seed": 964401,
            "layout": "History, shared error, twin, clean / stale / repair / rollback, policy. Includes 8 SQL reads and complete posterior, wall and process ns. DP initialization separate. Page count and size of shared DB.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
