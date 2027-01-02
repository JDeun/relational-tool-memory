"""R9464. Share a single eight-read SQLite transcript among five beliefs."""

import sqlite3
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaycopyprior_data as m
from rtm_repair_memodaycopyprior_kernel import estimate
from rtm_repair_memodaytwincache_exact import best
from rtm_repair_memodaytwincache_measure import GET, REPAIR, probe


def measure(bank):
    shape = (len(bank["old"]), len(m.WORLDS), 2, 4)
    raw = {k: np.empty((*shape, 8), np.int8) for k in ("site", "copy", "reply")}
    raw["prob"] = np.empty((*shape, 5, 32), np.float64)
    for k in ("ns", "decodeNs"):
        raw[k] = np.empty((*shape, 2), np.int64)
    code = bank["route"][:, 1].tolist()
    start = perf_counter_ns()
    best((0,) * 5)
    raw["build"] = np.asarray(perf_counter_ns() - start, np.int64)
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE records(site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        db.execute(
            "CREATE TABLE lookup(replica INTEGER,site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(replica,site,code)) WITHOUT ROWID"
        )

        def query(replica, site):
            return db.execute(GET, (replica, site, code[site])).fetchone()[0]

        for i, world, twin in np.ndindex(shape[:3]):
            old = bank["old"][i]
            previous = old.tolist()
            history = bank["history"][i]
            order = bank["order"][i].tolist()
            truth = bank["truth"][i, twin].tolist()
            faulty = bank["cache"][i, world, twin].tolist()
            with db:
                db.executemany(
                    "INSERT OR REPLACE INTO records VALUES(?,?,?)",
                    [(s, code[s], truth[s]) for s in range(32)],
                )
                db.executemany(
                    "INSERT OR REPLACE INTO lookup VALUES(?,?,?,?)",
                    [(r, s, code[s], truth[s]) for r, s in np.ndindex(2, 32)],
                )
                for phase in range(4):
                    if phase == 1:
                        db.executemany(
                            "UPDATE lookup SET sign=? WHERE replica=? AND site=? AND code=?",
                            [
                                (faulty[r][s], r, s, code[s])
                                for r, s in np.ndindex(2, 32)
                            ],
                        )
                    elif phase == 2:
                        db.execute("SAVEPOINT repair")
                        db.execute(REPAIR)
                    elif phase == 3:
                        db.execute("ROLLBACK TO repair")
                        db.execute("RELEASE repair")

                    idx = (i, world, twin, phase)
                    cpu = process_time_ns()
                    start = perf_counter_ns()
                    log, _ = probe(query, previous, order, "dp")
                    elapsed = perf_counter_ns() - start
                    raw["ns"][idx] = elapsed, process_time_ns() - cpu

                    site, copy, reply = (raw[k][idx] for k in ("site", "copy", "reply"))
                    site[:], copy[:], reply[:] = zip(*log, strict=True)
                    cpu = process_time_ns()
                    start = perf_counter_ns()
                    prob = estimate(history, old, site, copy, reply)
                    elapsed = perf_counter_ns() - start
                    raw["decodeNs"][idx] = elapsed, process_time_ns() - cpu
                    if prob.shape != (5, 32):
                        raise ValueError("Expected five posteriors over 32 sites")
                    raw["prob"][idx] = prob
        raw["pages"] = np.asarray(
            [
                db.execute("PRAGMA " + field).fetchone()[0]
                for field in ("page_count", "page_size")
            ]
        )
    finally:
        db.close()
    return raw


def main(dest):
    out = dest / m.file(9464, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank = m.read(9463)
    raw = measure(bank)
    m.io.save(
        out,
        {
            "run": 9464,
            "registration": m.REG,
            "sources": [m.PINS[9463]],
            "sqlite": sqlite3.sqlite_version,
            "policy": "dp",
            "worlds": m.WORLDS,
            "readers": m.POLICIES,
            "layout": (
                "History, copy condition, twin, clean / stale / repair / rollback. "
                "Each ns pair is wall and process time for the R9454 DP probe "
                "including eight SQL reads and its independent posterior. "
                "decodeNs is separate wall and process time for all five readers "
                "on that transcript. DP build in wall ns. SQLite page count and page size."
            ),
        },
        raw,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    main(Path(sys.argv[1]))
