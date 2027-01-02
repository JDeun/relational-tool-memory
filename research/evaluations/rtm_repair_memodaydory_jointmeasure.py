"""Eight-read SQLite decisions with a shared budget for targets and controls."""

import sqlite3
from time import perf_counter_ns, process_time_ns

import numpy as np
from rtm_repair_memodaydory_sentinelmeasure import decide as baseline
from rtm_repair_memodaytwincache_measure import GET, REPAIR


def joint(query, old, order, table, history):
    """Apply the frozen policy using prior calibration and observed replies only."""
    counts = [0] * 7
    classes = [0] * 32
    log = []
    for _ in range(8):
        action, flips = table[history, tuple(counts)]
        if flips or action not in (0, 1, 2, 3):
            raise ValueError("Expected a nonterminal joint action")
        if action == 3:
            used = counts[5] + counts[6]
            if used >= 3:
                raise ValueError("Control budget exhausted")
            site = 32 + used
            replica = 0
            reply = query(replica, site)
            counts[5 if reply == 1 else 6] += 1
        else:
            if action and not counts[action - 1]:
                raise ValueError("Unavailable target class")
            site = next(s for s in order if classes[s] == action)
            replica = int(action != 0)
            reply = query(replica, site)
            mismatch = int(reply != old[site])
            if action:
                counts[action - 1] -= 1
            label = (2 + action if action else 1) + mismatch
            counts[label - 1] += 1
            classes[site] = label
        log.append((site, replica, reply))
    action, flips = table[history, tuple(counts)]
    if action != -1 or len(flips) != 6 or any(bit not in (0, 1) for bit in flips):
        raise ValueError("Expected six terminal flip decisions")
    pred = np.array(old, dtype=np.int8, copy=True)
    pred[np.asarray(flips, dtype=bool)[classes]] *= -1
    return log, pred


def _decide(query, old, order, table, plan, belief, prior, arm):
    if arm < 2:
        # The previous study numbered R9668 and the three-control gate 1 and 2.
        return baseline(query, old, order, plan, belief, arm + 1)
    return joint(query, old, order, table, 9 if arm == 2 else prior)


def measure(bank, table, plan, belief, seed=976705):
    """Time each policy including calibration retrieval, excluding SQL setup."""
    n = len(bank["old"])
    sentinel, prior = bank["sentinel"], bank["prior"]
    if (
        not n
        or sentinel.shape != (n, 3, 2, 3)
        or sentinel.dtype != np.int8
        or not np.isin(sentinel, (-1, 1)).all()
        or prior.shape != (n, 3)
        or prior.dtype.kind not in "iu"
        or (prior < 0).any()
        or (prior > 8).any()
        or bank["order"].dtype.kind not in "iu"
        or not np.array_equal(
            np.sort(bank["order"], axis=-1), np.broadcast_to(np.arange(32), (n, 32))
        )
    ):
        raise ValueError("Expected three controls, calibration counts and site orders")

    shape = (n, 3, 2, 4, 3, 4)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "copy", "reply")}
    raw["pred"] = np.empty((*shape, 32), np.int8)
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(seed)
    raw["schedule"] = (
        np.stack([rng.permutation(4) for _ in range(n * 72)])
        .reshape(shape)
        .astype(np.int8)
    )

    codes = bank["route"][:, 1].tolist() + [32, 33, 34]
    addresses = list(np.ndindex(2, 32)) + [(0, s) for s in range(32, 35)]
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE records(site INTEGER,code INTEGER,sign INTEGER,"
            "PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        db.execute(
            "CREATE TABLE lookup(replica INTEGER,site INTEGER,code INTEGER,"
            "sign INTEGER,PRIMARY KEY(replica,site,code)) WITHOUT ROWID"
        )

        def query(replica, site):
            return db.execute(GET, (replica, site, codes[site])).fetchone()[0]

        # Each link condition gets its own clean-to-rollback transaction.
        # Only the three stale control signs vary across link conditions.
        for i, shared, twin, link in np.ndindex(n, 3, 2, 3):
            old = bank["old"][i].tolist()
            order = bank["order"][i].tolist()
            clean = bank["truth"][i, twin].tolist() + [1] * 3
            faulty = bank["cache"][i, shared, twin].tolist()
            faulty[0].extend(sentinel[i, link, twin].tolist())
            with db:
                db.executemany(
                    "INSERT OR REPLACE INTO records VALUES(?,?,?)",
                    [(s, codes[s], clean[s]) for s in range(35)],
                )
                db.executemany(
                    "INSERT OR REPLACE INTO lookup VALUES(?,?,?,?)",
                    [(r, s, codes[s], clean[s]) for r, s in addresses],
                )
                for phase in range(4):
                    if phase == 1:
                        db.executemany(
                            "UPDATE lookup SET sign=? WHERE replica=? AND site=? AND code=?",
                            [(faulty[r][s], r, s, codes[s]) for r, s in addresses],
                        )
                    elif phase == 2:
                        db.execute("SAVEPOINT repair")
                        db.execute(REPAIR)
                    elif phase == 3:
                        db.execute("ROLLBACK TO repair")
                        db.execute("RELEASE repair")
                    cell = (i, shared, twin, phase, link)
                    for arm in raw["schedule"][cell].tolist():
                        idx = (*cell, arm)
                        cpu = process_time_ns()
                        start = perf_counter_ns()
                        log, pred = _decide(
                            query,
                            old,
                            order,
                            table,
                            plan,
                            belief,
                            int(prior[i, link]),
                            arm,
                        )
                        raw["ns"][idx] = (
                            perf_counter_ns() - start,
                            process_time_ns() - cpu,
                        )
                        raw["site"][idx], raw["copy"][idx], raw["reply"][idx] = zip(
                            *log, strict=True
                        )
                        raw["pred"][idx] = pred
        raw["pages"] = np.asarray(
            [
                db.execute("PRAGMA " + name).fetchone()[0]
                for name in ("page_count", "page_size")
            ],
            dtype=np.int64,
        )
    finally:
        db.close()
    return raw
