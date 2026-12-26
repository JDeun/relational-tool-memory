"""R9431. Observe four panels before faults, after faults, on repair and rollback."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayblindrank_data as m
from rtm_repair_memodaymirrorprobe_measure import REPAIR, create

# A single cache-only query returns signed code-one responses in panel order.
SELECT = (
    "WITH q(pos,site,code) AS (VALUES "
    + ",".join(f"({i},?,?)" for i in range(8))
    + ") SELECT 2*c.bit-1 FROM q JOIN cache c USING(site,code) ORDER BY q.pos"
)


def _provision(db, route, truth):
    bits = (truth[:, None] > 0) == np.arange(2)
    rows = np.column_stack((np.arange(32).repeat(2), route.ravel(), bits.ravel()))
    params = rows.tolist()
    for table in ("records", "cache"):
        db.executemany(f"INSERT OR REPLACE INTO {table} VALUES(?,?,?)", params)


def _params(route, sample):
    if (
        sample.shape != (8,)
        or sample.dtype.kind not in "iu"
        or len(set(sample)) != 8
        or sample.min() < 0
        or sample.max() >= 32
    ):
        raise ValueError("Expected eight distinct sites")
    return np.column_stack((sample, route[sample, 1])).ravel().tolist()


def _observe(db, params, raw, index):
    cpu = process_time_ns()
    start = perf_counter_ns()
    rows = db.execute(SELECT, params).fetchall()
    elapsed = perf_counter_ns() - start
    process = process_time_ns() - cpu
    if len(rows) != 8:
        raise ValueError("Incomplete cache panel")
    raw["wall"][index] = elapsed
    raw["cpu"][index] = process
    raw["observed"][index] = [row[0] for row in rows]


def measure(bank):
    rng = np.random.default_rng(943101)
    order = np.stack([rng.permutation(28) for _ in range(128)])
    shape = (128, 7, 4, 4)
    raw = {
        "observed": np.empty((*shape, 8), np.int8),
        "wall": np.empty(shape, np.int64),
        "cpu": np.empty(shape, np.int64),
        "order": order,
    }
    route = bank["route"]
    db = sqlite3.connect(":memory:")
    try:
        create(db)
        for i, stream in enumerate(order):
            faults = [(int(site),) for site in np.flatnonzero(bank["fault"][i])]
            panels = [_params(route, panel) for panel in bank["sample"][i]]
            for step in stream:
                world, arm = divmod(int(step), 4)
                key = i, world, arm
                params = panels[arm]
                _provision(db, route, bank["truth"][i, world])
                _observe(db, params, raw, (*key, 0))
                # Both codes at a site share the same fault across all panels.
                db.executemany("UPDATE cache SET bit=1-bit WHERE site=?", faults)
                _observe(db, params, raw, (*key, 1))
                db.execute("SAVEPOINT repair")
                db.execute(REPAIR)
                _observe(db, params, raw, (*key, 2))
                db.execute("ROLLBACK TO repair")
                db.execute("RELEASE repair")
                _observe(db, params, raw, (*key, 3))
    finally:
        db.close()
    return raw


def main(dest):
    out = dest / m.file(9431, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9431,
            "registration": m.REG,
            "sources": [m.PINS[9430]],
            "seed": 943101,
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History, world, panel, phase, eight signed code-one replies in sample order. Phases clean, faulty, repaired and rolled back. Wall and CPU ns for one ordered SQLite SELECT and fetchall per phase, excluding binding preparation, cache setup, mutation and NumPy storage.",
        },
        measure(m.read(9430)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
