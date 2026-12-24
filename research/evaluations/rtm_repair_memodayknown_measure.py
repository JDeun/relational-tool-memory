"""R9503. Run each policy against the same SQLite target and reference rows."""

import sqlite3
import sys
from functools import cache
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayknown_theory as m


@cache
def posterior(c, e):
    return np.asarray(m.belief(c, e)[0], float)


def probe(query, old, order, fixed):
    state = m.FIRST
    evidence = [0] * 32
    log = []
    for _ in range(8):
        ref = m.solve(state, fixed)[1]
        t, _, c, _ = state
        site = 32 + c if ref else order[t]
        reply = query(site)
        bit = int(reply != (1 if ref else old[site]))
        if not ref:
            evidence[site] = 1 + bit
        log.append((site, reply))
        state = m.advance(state, ref, bit)
    return log, posterior(*state[2:])[evidence]


def measure(bank, best):
    n = len(bank["old"])
    shape = (n, 3, 2, 4, 3)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "reply")}
    raw["prob"] = np.empty((*shape, 32))
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(950301)
    raw["schedule"] = (
        np.stack([rng.permutation(3) for _ in range(n * 24)])
        .reshape(shape)
        .astype(np.int8)
    )
    policies = (-1, best, 0)
    start = perf_counter_ns()
    for k in policies:
        m.solve(m.FIRST, k)
    raw["build"] = np.asarray(perf_counter_ns() - start)
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE lookup(site INTEGER PRIMARY KEY, answer INTEGER, truth INTEGER)"
        )

        def query(site):
            return db.execute(
                "SELECT answer FROM lookup WHERE site=?", (site,)
            ).fetchone()[0]

        for i, scenario, twin in np.ndindex(n, 3, 2):
            order = bank["order"][i].tolist()
            old = bank["old"][i].tolist()
            truth = bank["truth"][i, twin].tolist() + [1] * 8
            faulty = (
                bank["target"][i, twin].tolist()
                + bank["reference"][i, scenario, twin].tolist()
            )
            with db:
                db.executemany(
                    "INSERT OR REPLACE INTO lookup VALUES(?,?,?)",
                    [(j, s, s) for j, s in enumerate(truth)],
                )
                for phase in range(4):
                    if phase == 1:
                        db.executemany(
                            "UPDATE lookup SET answer=? WHERE site=?",
                            [(s, j) for j, s in enumerate(faulty)],
                        )
                    elif phase == 2:
                        db.execute("SAVEPOINT repair")
                        db.execute("UPDATE lookup SET answer=truth")
                    elif phase == 3:
                        db.execute("ROLLBACK TO repair")
                        db.execute("RELEASE repair")
                    for arm in raw["schedule"][i, scenario, twin, phase]:
                        idx = (i, scenario, twin, phase, arm)
                        cpu = process_time_ns()
                        start = perf_counter_ns()
                        log, p = probe(query, old, order, policies[arm])
                        raw["ns"][idx] = (
                            perf_counter_ns() - start,
                            process_time_ns() - cpu,
                        )
                        raw["site"][idx], raw["reply"][idx] = zip(*log, strict=True)
                        raw["prob"][idx] = p
        raw["pages"] = np.array(
            [
                db.execute("PRAGMA " + key).fetchone()[0]
                for key in ("page_count", "page_size")
            ]
        )
    finally:
        db.close()
    return raw


def main(dest):
    out = dest / m.file(9503, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    raw = measure(m.read(9502), int(m.read(9501)["best"]))
    m.io.save(
        out,
        {
            "run": 9503,
            "registration": m.REG,
            "sources": [m.PINS[i] for i in (9501, 9502)],
            "arms": m.ARMS,
            "scenarios": m.SCENARIOS,
            "seed": 950301,
            "sqlite": sqlite3.sqlite_version,
            "layout": "History, reference channel, twin, clean/stale/repair/rollback, strategy. Sites 32..39 are references. Eight SQL reads per call. Wall and process ns, Bellman table initialization separate.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
