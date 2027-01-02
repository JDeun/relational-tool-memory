"""CPU SQLite replay of five equal-budget source decisions with repair and undo."""

import sqlite3
from time import perf_counter_ns, process_time_ns

import numpy as np
from rtm_repair_memodaycopyplan_measure import probe
from rtm_repair_memodaytwincache_measure import GET, REPAIR


def controls(n, seed=976503):
    """Share three random draws across link conditions and both twins."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(32, size=(n, 3))
    coin = rng.integers(2, size=n)
    threshold = np.empty((n, 3, 2), np.int8)
    threshold[:, 0] = (12, 1)
    threshold[:, 1] = np.where(coin[:, None] == 0, 12, 1)
    threshold[:, 2] = (1, 12)
    wrong = draws[:, None, None, :] < threshold[..., None]
    return np.where(wrong, -1, 1).astype(np.int8)


def decide(query, old, order, table, belief, arm):
    """Read eight signs. Only observations, history and the frozen plan are visible."""
    pred = np.array(old, dtype=np.int8, copy=True)
    if arm == 1:
        log, probability = probe(query, old, order, table, belief)
        pred[probability > 0.5] *= -1
        return log, pred
    if arm == 0:
        sites = order[:8]
    elif arm in (2, 3, 4):
        start = 32 + 3 * (int(arm) - 2)
        sites = [*range(start, start + 3), *order[:5]]
    else:
        raise ValueError("Unknown sentinel policy")

    # Collect all eight replies even if the first sentinel fails.
    log = [(site, 0, query(0, site)) for site in sites]
    if arm == 0 or all(answer == 1 for _, _, answer in log[:3]):
        for site, _, answer in log[0 if arm == 0 else 3 :]:
            pred[site] = answer
    return log, pred


def measure(bank, tables, belief, seed=976504):
    """Time every decision on clean, stale, repaired and rolled-back replicas."""
    n = len(bank["old"])
    sentinels = bank["sentinel"]
    if (
        not n
        or len(tables) != 3
        or sentinels.shape != (n, 3, 2, 3)
        or sentinels.dtype != np.int8
        or not np.isin(sentinels, (-1, 1)).all()
        or bank["order"].dtype.kind not in "iu"
        or not np.array_equal(
            np.sort(bank["order"], axis=-1), np.broadcast_to(np.arange(32), (n, 32))
        )
    ):
        raise ValueError(
            "Expected three frozen tables, signed controls and site orders"
        )

    shape = (n, 3, 2, 4, 5)
    raw = {k: np.empty((*shape, 8), np.int8) for k in ("site", "copy", "reply")}
    raw["pred"] = np.empty((*shape, 32), np.int8)
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(seed)
    raw["schedule"] = (
        np.stack([rng.permutation(5) for _ in range(n * 24)])
        .reshape(shape)
        .astype(np.int8)
    )
    codes = bank["route"][:, 1].tolist() + list(range(32, 41))
    addresses = list(np.ndindex(2, 32)) + [(0, s) for s in range(32, 41)]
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

        def query(rep, site):
            return db.execute(GET, (rep, site, codes[site])).fetchone()[0]

        for i, shared, twin in np.ndindex(n, 3, 2):
            old = bank["old"][i].tolist()
            order = bank["order"][i].tolist()
            clean = bank["truth"][i, twin].tolist() + [1] * 9
            faulty = bank["cache"][i, shared, twin].tolist()
            faulty[0].extend(sentinels[i, :, twin].reshape(9).tolist())
            with db:
                db.executemany(
                    "INSERT OR REPLACE INTO records VALUES(?,?,?)",
                    [(s, codes[s], clean[s]) for s in range(41)],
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
                    for arm in raw["schedule"][i, shared, twin, phase].tolist():
                        idx = (i, shared, twin, phase, arm)
                        cpu = process_time_ns()
                        start = perf_counter_ns()
                        log, pred = decide(query, old, order, tables[1], belief, arm)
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
