"""R9454. Spend exactly eight SQL reads with no access to truth or replica quality."""

import sqlite3
from functools import cache
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaytwincache_data as m
from rtm_repair_memodaytwincache_exact import belief, best

GET = "SELECT sign FROM lookup WHERE replica=? AND site=? AND code=?"
REPAIR = "UPDATE lookup SET sign=(SELECT sign FROM records WHERE site=lookup.site AND code=lookup.code)"


@cache
def posterior(state):
    return np.array([float(x) for x in belief(state)])


def choose(policy, state, step):
    if policy == "dp":
        return best(state)[1]
    if policy == "fresh" or step < (4 if policy == "pairs" else 6):
        return 0
    if policy == "uniform":
        return -1
    if policy == "pairs":
        return 1 if state[0] else 2
    if policy == "conflicts":
        return 2 if state[1] else 1
    raise ValueError("Unknown strategy")


def probe(query, old, order, policy):
    # 0 means unseen. 1 and 2 are singleton agreement and conflict.
    classes = [0] * 32
    counts = [0] * 5
    transcript = []
    for step in range(8):
        action = choose(policy, tuple(counts), step)
        if action == -1:
            site = next(i for i in order if classes[i] in (1, 2))
        else:
            site = next(i for i in order if classes[i] == action)
        first = classes[site]
        copy = int(first != 0)
        answer = query(copy, site)
        bit = int(answer != old[site])
        if first:
            counts[first - 1] -= 1
            label = 2 + first + bit
        else:
            label = 1 + bit
        classes[site] = label
        counts[label - 1] += 1
        transcript.append((site, copy, answer))
    return transcript, posterior(tuple(counts))[classes]


def measure(bank):
    size = len(bank["old"])
    shape = (size, 2, 2, 4, 5)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "copy", "reply")}
    raw["prob"] = np.empty((*shape, 32))
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(945401)
    raw["schedule"] = (
        np.stack([rng.permutation(5) for _ in range(size * 16)])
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
                        log, p = probe(query, old, order, m.POLICIES[arm])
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
    out = dest / m.file(9454, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    raw = measure(m.read(9453))
    m.io.save(
        out,
        {
            "run": 9454,
            "registration": m.REG,
            "sources": [m.PINS[9453]],
            "policies": m.POLICIES,
            "sqlite": sqlite3.sqlite_version,
            "seed": 945401,
            "layout": "History, shared error, twin, clean / stale / repair / rollback, policy. Includes 8 SQL reads and complete posterior, wall and process ns. DP initialization separate. Page count and size of shared DB.",
        },
        raw,
    )


if __name__ == "__main__":
    import sys
    from pathlib import Path

    main(Path(sys.argv[1]))
