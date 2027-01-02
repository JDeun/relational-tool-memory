"""R9649. Randomly share the cache error at half the sites in the middle regime."""

import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaypartial_data as m
import rtm_repair_memodayscalelog_data as history
from rtm_repair_memodaytwincache_data import POLICIES, generate
from rtm_repair_memodaytwincache_measure import GET, REPAIR, best, probe


def partial(bank):
    cache = bank["cache"]
    mask = np.random.default_rng(964902).integers(2, size=(len(cache), 32)).astype(bool)
    middle = np.where(mask[:, None, None, :], cache[:, 1], cache[:, 0])
    return {
        **bank,
        "mask": mask,
        "cache": np.stack((cache[:, 0], middle, cache[:, 1]), axis=1),
    }


def measure(bank):
    size = len(bank["old"])
    shape = (size, 3, 2, 4, 5)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "copy", "reply")}
    raw["prob"] = np.empty((*shape, 32))
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(964903)
    raw["schedule"] = (
        np.stack([rng.permutation(5) for _ in range(size * 24)])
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

        for i, shared, twin in np.ndindex(size, 3, 2):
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
                        log, p = probe(query, old, order, POLICIES[arm])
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
    out = dest / m.file(9649, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank = partial(generate(history.read(9329)["route"], 964901))
    raw = measure(bank)
    m.io.save(
        out,
        m.meta(
            9649,
            [9329],
            "History, copy probability 0/half/one, twin, clean/stale/repaired/rollback, probe policy. Timing wall and CPU ns. One coin per site shared by twins.",
            seed=964901,
            mask_seed=964902,
            order_seed=964903,
            sqlite=sqlite3.sqlite_version,
            policies=POLICIES,
        ),
        {**bank, **raw},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
