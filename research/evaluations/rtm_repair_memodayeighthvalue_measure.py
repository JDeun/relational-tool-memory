"""R9397. One SQL query for seven reports, then a single adaptive lookup."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayeighthvalue_fit as m
from rtm_repair_memodayprobeagain_measure import FINAL, SQL, setup
from rtm_repair_memodayuniquereply_measure import decide as reference


def live(conn, route, total, tie, masks, reward):
    order, old, now = m.rank(total, tie)
    initial = order[:7]
    params = np.column_stack((initial, route[initial, 1])).ravel().tolist()
    first = np.zeros(32, np.int8)
    for site, bit in conn.execute(SQL, params).fetchall():
        first[site] = 2 * bit - 1
    j, base = m.candidate(first, order, old, now, masks)
    cell = m.bucket(first, order, old, now, masks, j, base)
    repeat = cell >= 0 and reward[cell] > 0
    site = int(order[j if repeat else 7])
    bit = conn.execute(FINAL, (int(repeat), site, int(route[site, 1]))).fetchone()[0]
    final = first.copy()
    final[site] = 2 * bit - 1
    return site, first, final, m.decide(final, old, now, masks), cell


def measure(bank, reward):
    rng = np.random.default_rng(939701)
    steps = np.stack([rng.permutation(54) for _ in range(128)])
    bad = np.random.default_rng(939702).integers(8, size=128)
    centered = bank["episodes"] - bank["episodes"].mean(2, keepdims=True)
    axis = np.linalg.svd(centered, full_matrices=False)[2][:, 0]
    group = (axis > 0) == (axis[:, :1] > 0)
    shape = (128, 6, 3, 3)
    raw = {k: np.empty(shape, np.int64) for k in ("last", "wall", "cpu")}
    raw.update(
        probe=np.empty((*shape, 32), np.int8),
        sign=np.empty((*shape, 32), np.int8),
        cell=np.full(shape[:-1], -1, np.int8),
        first=np.zeros((*shape[:-1], 32), np.int8),
        order=np.empty((128, 8), np.int64),
        damage=bad,
        group=group,
        runOrder=steps,
    )
    route = bank["route"]
    conn = sqlite3.connect(":memory:")
    try:
        conn.execute(
            "CREATE TABLE replies(site INTEGER,code INTEGER,once_bit INTEGER,next_bit INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        for i, stream in enumerate(steps):
            masks = np.stack((np.arange(32) < 16, group[i]))
            total, tie = bank["totals"][i], bank["tie"][i]
            order = m.rank(total, tie)[0]
            raw["order"][i] = order
            for step in stream:
                w, c, a = map(int, np.unravel_index(step, shape[1:]))
                pos = i, w, c, a
                setup(conn, route, bank["truth"][i, w], order[bad[i]], c)
                cpu = process_time_ns()
                start = perf_counter_ns()
                if a == 2:
                    site, first, final, sign, cell = live(
                        conn, route, total, tie, masks, reward
                    )
                else:
                    site, first, final, sign = reference(
                        conn, route, total, tie, masks, 2 * a, 0
                    )
                raw["wall"][pos] = perf_counter_ns() - start
                raw["cpu"][pos] = process_time_ns() - cpu
                if a == 2:
                    raw["cell"][pos[:3]] = cell
                initial = raw["first"][pos[:3]]
                if initial.any() and not np.array_equal(initial, first):
                    raise ValueError("Mismatched first seven")
                initial[:] = first
                raw["last"][pos] = site
                raw["probe"][pos] = final
                raw["sign"][pos] = sign
    finally:
        conn.close()
    return raw


def main(dest):
    out = dest / m.file(9397, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9397,
            "registration": m.REG,
            "sources": [m.PINS[n] for n in (9395, 9396)],
            "seeds": [939701, 939702],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "Novel, strict, learned. Paired SQLite responses, eighth address, directions and wall and CPU ns for full decision.",
        },
        measure(m.read(9396), m.read(9395)["reward"]),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
