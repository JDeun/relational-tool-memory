"""R9613. Random and two frozen priority orders with identical eight-read DP."""

import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayscalelog_data as source
import rtm_repair_memodaytwincache_data as twin
from rtm_repair_memodaytwincache_exact import best
from rtm_repair_memodaytwincache_measure import GET, REPAIR, probe

POLICIES = ("random", "qwen", "gemma")


def ordered(order, priority, arm):
    if arm == 0:
        return order.copy()
    weights = priority[arm - 1]
    return sorted(order, key=lambda site: weights[site % 16], reverse=True)


def measure(bank, priority):
    if (
        priority.shape != (2, 16)
        or priority.dtype != np.float64
        or not np.isfinite(priority).all()
    ):
        raise ValueError("Expected two finite FP64 context priority vectors")
    size = len(bank["old"])
    shape = (size, 2, 2, 4, 3)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "copy", "reply")}
    raw["prob"] = np.empty((*shape, 32))
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(961302)
    raw["schedule"] = (
        np.stack([rng.permutation(3) for _ in range(size * 16)])
        .reshape(*shape)
        .astype(np.int8)
    )
    code = bank["route"][:, 1].tolist()
    start = perf_counter_ns()
    best((0,) * 5)
    build = perf_counter_ns() - start
    raw["build"] = np.asarray(build)
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE records(site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        db.execute(
            "CREATE TABLE lookup(replica INTEGER,site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(replica,site,code)) WITHOUT ROWID"
        )

        def query(rep, site):
            return db.execute(GET, (rep, site, code[site])).fetchone()[0]

        for i, shared, twin in np.ndindex(size, 2, 2):
            old = bank["old"][i].tolist()
            order = bank["order"][i].tolist()
            truth = bank["truth"][i, twin].tolist()
            faulty = bank["cache"][i, shared, twin].tolist()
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
                    for arm in raw["schedule"][i, shared, twin, phase]:
                        idx = (i, shared, twin, phase, arm)
                        cpu = process_time_ns()
                        start = perf_counter_ns()
                        selected = ordered(order, priority, int(arm))
                        log, p = probe(query, old, selected, "dp")
                        raw["ns"][idx] = (
                            perf_counter_ns() - start,
                            process_time_ns() - cpu,
                        )
                        raw["site"][idx], raw["copy"][idx], raw["reply"][idx] = zip(
                            *log, strict=True
                        )
                        raw["prob"][idx] = p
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
    import rtm_repair_memodayprobepriority_data as m

    out = dest / m.file(9613, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    priority = m.read(9612)["priority"]
    bank = twin.generate(source.read(9329)["route"], 961301)
    raw = measure(bank, priority)
    if raw.keys() & bank.keys():
        raise ValueError("Duplicate arrays")
    raw.update(bank)
    m.io.save(
        out,
        {
            "run": 9613,
            "registration": m.REG,
            "sources": [m.PINS[9329], m.PINS[9612]],
            "policies": POLICIES,
            "sqlite": sqlite3.sqlite_version,
            "seed": 961301,
            "scheduleSeed": 961302,
            "layout": "History, shared error, twin, clean / stale / repair / rollback, order. Includes copying or stable descending priority sort, 8 SQL reads and complete DP posterior, wall and process ns. DP initialization separate. Page count and size of shared DB.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
