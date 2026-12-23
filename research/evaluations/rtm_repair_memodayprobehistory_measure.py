"""R9334. Probe only the selected eight current code actions in SQLite."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayprobehistory_data as m

SQL = (
    "WITH q(site,code) AS (VALUES "
    + ",".join(["(?,?)"] * 8)
    + ") SELECT q.site,s.action FROM q JOIN current_rule s ON s.site=q.site AND s.code=q.code"
)


def query(conn, route, totals, tie):
    recent = totals[1]
    long = totals[0] - recent
    disagreement = np.where(long >= 0, recent < 0, recent > 0)
    idx = np.lexsort((tie, -np.abs(recent), ~disagreement))[:8]
    params = np.column_stack((idx, route[idx, 1])).ravel().tolist()
    rows = conn.execute(SQL, params).fetchall()
    return idx, rows


def reset(conn, route, truth):
    vals = ((truth[:, None] > 0) == np.arange(2)).astype(int)
    items = np.column_stack(
        (np.arange(32).repeat(2), route.ravel(), vals.ravel())
    ).tolist()
    conn.executemany("INSERT OR REPLACE INTO current_rule VALUES (?,?,?)", items)


def measure(bank):
    conn = sqlite3.connect(":memory:")
    shape = (128, 3, 4)
    wall = np.zeros(shape, dtype=np.int64)
    cpu = np.zeros_like(wall)
    signal = np.zeros(shape + (32,), dtype=np.int8)
    chosen = np.empty(shape + (8,), dtype=np.int64)
    rng = np.random.default_rng(933401)
    run_order = np.stack([rng.permutation(12) for _ in range(128)])
    route = bank["route"]
    try:
        conn.execute(
            "CREATE TABLE current_rule(site INTEGER,code INTEGER,action INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        for i, order in enumerate(run_order):
            for j in order:
                size, w = divmod(int(j), 4)
                pos = i, size, w
                reset(conn, route, bank["truth"][i, w])
                totals, tie = bank["totals"][i, size], bank["tie"][i]
                c = process_time_ns()
                t = perf_counter_ns()
                idx, rows = query(conn, route, totals, tie)
                wall[pos] = perf_counter_ns() - t
                cpu[pos] = process_time_ns() - c
                if len(rows) != 8 or {r[0] for r in rows} != set(idx):
                    raise ValueError("Probe budget not met")
                chosen[pos] = idx
                for site, bit in rows:
                    signal[pos][site] = 2 * bit - 1
    finally:
        conn.close()
    if not np.all(chosen == chosen[:, :, :1]):
        raise ValueError("Hidden state affected choice")
    return {
        "order": chosen[:, :, 0].copy(),
        "probe": signal,
        "wall": wall,
        "cpu": cpu,
        "runOrder": run_order,
    }


def main(dest):
    out = dest / m.file(9334, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    raw = measure(m.read(9333))
    m.io.save(
        out,
        {
            "run": 9334,
            "registration": m.REG,
            "sources": [m.PINS[9333]],
            "seed": 933401,
            "arch": platform.machine(),
            "platform": platform.system(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "layout": "Nanoseconds for ranking and a single live eight-key SQL lookup. In-memory sandbox configuration and post-lookup checks excluded. All policies observe the same rows.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
