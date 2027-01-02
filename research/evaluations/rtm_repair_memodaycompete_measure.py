"""R9344. Run the same SQL intervention without access to hidden groups."""

import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaycompete_data as m
from rtm_repair_memodayprobehistory_measure import query, reset


def measure(bank):
    route = bank["route"]
    wall = np.zeros((128, 6), np.int64)
    cpu = np.zeros_like(wall)
    probe = np.zeros((128, 6, 32), np.int8)
    order = np.empty((128, 6, 8), np.int64)
    rng = np.random.default_rng(934401)
    run_order = np.stack([rng.permutation(6) for _ in range(128)])
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE current_rule(site INTEGER,code INTEGER,action INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        for i, row in enumerate(run_order):
            for j in row:
                reset(conn, route, bank["truth"][i, j])
                totals, tie = bank["totals"][i], bank["tie"][i]
                c = process_time_ns()
                t = perf_counter_ns()
                idx, rows = query(conn, route, totals, tie)
                wall[i, j] = perf_counter_ns() - t
                cpu[i, j] = process_time_ns() - c
                if len(rows) != 8 or {k for k, v in rows} != set(idx):
                    raise ValueError("Unexpected SQL budget")
                order[i, j] = idx
                for k, v in rows:
                    probe[i, j, k] = 2 * v - 1
    finally:
        conn.close()
    if not (order == order[:, :1]).all():
        raise ValueError("Selection depended on an unseen outcome")
    return {
        "damage": np.random.default_rng(934402).integers(8, size=128),
        "wall": wall,
        "cpu": cpu,
        "order": order[:, 0].copy(),
        "probe": probe,
        "runOrder": run_order,
    }


def main(dest):
    out = dest / m.file(9344, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9344,
            "registration": m.REG,
            "sources": [m.PINS[9343]],
            "sqlite": sqlite3.sqlite_version,
            "seeds": [934401, 934402],
            "layout": "Nanoseconds for selection and eight joined SQL replies in one statement. Source observations common to all six worlds.",
        },
        measure(m.read(9343)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
