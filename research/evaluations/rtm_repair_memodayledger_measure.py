"""R9510. Spend the last query on a trusted record or another shared cache row."""

import sqlite3
import sys
from functools import cache
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayledger_data as m


# Integer masses of (unchanged, changed) for unseen, matching and conflicting
# cache evidence. Each row sums to the same total under either regime, so no
# collection of cache answers changes the regime odds on its own.
def masses(q, e):
    return ((32 - q, q), ((32 - q) * (32 - e), q * e), ((32 - q) * e, q * (32 - e)))


MASS = (masses(1, 12), masses(12, 1))


@cache
def posterior(evidence=0, flip=None):
    weights = [1 if flip is None else table[evidence][flip] for table in MASS]
    return np.array(
        [
            sum(w * table[k][1] for w, table in zip(weights, MASS, strict=True))
            / (sum(weights) * sum(MASS[0][k]))
            for k in range(3)
        ]
    )


def probe(query, old, order, arm):
    if arm not in m.ARMS:
        raise ValueError("Unknown query strategy")
    evidence = [0] * 32
    log = []
    for site in order[:7]:
        reply = query(site, 0)
        evidence[site] = 1 + int(reply != old[site])
        log.append((site, reply, 0))
    if arm == "conflict":
        site = next((s for s in order[:7] if evidence[s] == 2), order[7])
    elif arm == "first":
        site = order[0]
    else:
        site = order[7]
    ledger = int(arm != "cache")
    reply = query(site, ledger)
    log.append((site, reply, ledger))
    bit = int(reply != old[site])
    if ledger:
        prob = posterior(evidence[site], bit)[evidence]
        prob[site] = bit
    else:
        evidence[site] = 1 + bit
        prob = posterior()[evidence]
    return log, prob


def measure(bank):
    n = len(bank["old"])
    shape = (n, 2, 4, 4)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "reply", "ledger")}
    raw["prob"] = np.empty((*shape, 32))
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(9501001)
    raw["schedule"] = (
        np.stack([rng.permutation(4) for _ in range(n * 8)])
        .reshape(shape)
        .astype(np.int8)
    )
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE lookup(site INTEGER PRIMARY KEY, answer INTEGER, truth INTEGER)"
        )
        reads = (
            "SELECT answer FROM lookup WHERE site=?",
            "SELECT truth FROM lookup WHERE site=?",
        )

        def query(site, ledger):
            return db.execute(reads[ledger], (site,)).fetchone()[0]

        for i, twin in np.ndindex(n, 2):
            order = bank["order"][i].tolist()
            old = bank["old"][i].tolist()
            truth = bank["truth"][i, twin].tolist()
            faulty = bank["cache"][i, 1, twin, 0].tolist()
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
                    for arm in raw["schedule"][i, twin, phase]:
                        idx = (i, twin, phase, arm)
                        cpu = process_time_ns()
                        start = perf_counter_ns()
                        log, p = probe(query, old, order, m.ARMS[arm])
                        raw["ns"][idx] = (
                            perf_counter_ns() - start,
                            process_time_ns() - cpu,
                        )
                        raw["site"][idx], raw["reply"][idx], raw["ledger"][idx] = zip(
                            *log, strict=True
                        )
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
    out = dest / m.file(9510, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9510,
            "registration": m.REG,
            "sources": [m.PINS[9509]],
            "arms": m.ARMS,
            "seed": 9501001,
            "sqlite": sqlite3.sqlite_version,
            "layout": "History, twin, clean/stale/repair/rollback, strategy. Seven cache reads then a ledger or cache read. Ledger bits distinguish authoritative replies. Posterior probability of reversal for all sites. Wall and process ns.",
        },
        measure(m.read(9509)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
