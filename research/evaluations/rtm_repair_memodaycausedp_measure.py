"""R9640. Paired eight-read measurements of direction and cause policies."""

import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayscalelog_data as source
import rtm_repair_memodaytwincache_data as twin
from rtm_repair_memodaytwincache_measure import GET, REPAIR, posterior

POLICIES = ("direction", "cause")


def policies(saved):
    """Turn frozen action vectors into lookup tables before timing either arm."""
    states = saved["states"]
    if (
        states.ndim != 2
        or states.shape[1] != 5
        or states.dtype.kind not in "iu"
        or (states < 0).any()
    ):
        raise ValueError("Expected five integer evidence counts")
    keys = [tuple(row) for row in states.tolist()]
    if len(set(keys)) != len(keys) or (0,) * 5 not in keys:
        raise ValueError("Duplicate evidence counts or missing initial state")
    tables = []
    for field in ("standard", "actions"):
        vector = saved[field]
        if vector.shape != (len(keys),) or vector.dtype.kind not in "iu":
            raise ValueError("Expected an integer action per state")
        tables.append(dict(zip(keys, vector.tolist(), strict=True)))
    return tables


def probe(query, old, order, table):
    """Only observed replies, past directions and a fixed plan enter the policy."""
    classes = [0] * 32
    counts = [0] * 5
    transcript = []
    for _ in range(8):
        action = table[tuple(counts)]
        if action not in (0, 1, 2) or (action and not counts[action - 1]):
            raise ValueError("Infeasible read in the frozen policy")
        site = next(i for i in order if classes[i] == action)
        copy = int(action != 0)
        answer = query(copy, site)
        bit = int(answer != old[site])
        if action:
            counts[action - 1] -= 1
            label = 2 + action + bit
        else:
            label = 1 + bit
        classes[site] = label
        counts[label - 1] += 1
        transcript.append((site, copy, answer))
    return transcript, posterior(tuple(counts))[classes]


def measure(bank, tables):
    if len(tables) != 2 or tables[0].keys() != tables[1].keys():
        raise ValueError("Expected two policies on the same evidence states")
    size = len(bank["old"])
    shape = (size, 2, 2, 4, 2)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "copy", "reply")}
    raw["prob"] = np.empty((*shape, 32))
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(964002)
    raw["schedule"] = (
        np.stack([rng.permutation(2) for _ in range(size * 16)])
        .reshape(*shape)
        .astype(np.int8)
    )
    code = bank["route"][:, 1].tolist()
    start = perf_counter_ns()
    # Warm every terminal posterior, including states reached by only one arm.
    for state in tables[0]:
        if state[0] + state[1] + 2 * sum(state[2:]) == 8:
            posterior(state)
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
                        log, p = probe(query, old, order, tables[arm])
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
    import rtm_repair_memodaycausedp_data as m

    out = dest / m.file(9640, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    tables = policies(m.read(9639))
    bank = twin.generate(source.read(9329)["route"], 964001)
    raw = measure(bank, tables)
    if raw.keys() & bank.keys():
        raise ValueError("Duplicate arrays")
    raw.update(bank)
    m.io.save(
        out,
        {
            "run": 9640,
            "registration": m.REG,
            "sources": [m.PINS[9329], m.PINS[9639]],
            "policies": POLICIES,
            "sqlite": sqlite3.sqlite_version,
            "seed": 964001,
            "scheduleSeed": 964002,
            "layout": "History, shared error, twin, clean / stale / repair / rollback, direction or cause DP. Same site order and terminal reader. Wall and process ns include 8 SQL reads, action lookups and terminal posterior lookup. Build is separate posterior warmup. Page count and size of shared DB.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
