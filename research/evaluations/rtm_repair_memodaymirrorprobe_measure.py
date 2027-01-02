"""R9401. Intervene through two complementary codes and transactionally repair a cache."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaymirrorprobe_data as m
from rtm_repair_memodayeighthvalue_fit import candidate, decide, rank

FIRST = (
    "WITH q(site,code) AS (VALUES "
    + ",".join(["(?,?)"] * 7)
    + ") SELECT q.site,c.bit FROM q JOIN cache c USING(site,code)"
)
LAST = "SELECT bit FROM cache WHERE site=? AND code=?"
REPAIR = "UPDATE cache SET bit=(SELECT b.bit FROM records b WHERE b.site=cache.site AND b.code=cache.code)"


def create(db):
    for table in ("records", "cache"):
        db.execute(
            f"CREATE TABLE {table}(site INTEGER,code INTEGER,bit INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )


def provision(db, route, base, site, cause):
    if cause not in (0, 1, 2):
        raise ValueError("Invalid cache environment")
    state = base.copy()
    if cause == 0:
        state[site] *= -1
    bits = ((state[:, None] > 0) == np.arange(2)).astype(np.int8)
    cache = bits.copy()
    if cause == 1:
        cache[site, 1] ^= 1
    if cause == 2:
        cache[site] ^= 1
    for table, values in (("records", bits), ("cache", cache)):
        rows = np.column_stack([np.arange(32).repeat(2), route.ravel(), values.ravel()])
        db.executemany(f"INSERT OR REPLACE INTO {table} VALUES(?,?,?)", rows.tolist())


def select(first, order, old, now, masks, arm, random):
    if arm not in range(4) or not 0 <= random < 7:
        raise ValueError("Unknown policy or rank")
    if arm:
        j, _ = candidate(first, order, old, now, masks)
        if j >= 0:
            return int(order[random if arm == 3 else j]), int(arm == 1)
    return int(order[7]), 1


def read_cache(db, route, total, tie, masks, arm, random, fixed=None):
    order, old, now = rank(total, tie)
    initial = order[:7]
    params = np.column_stack((initial, route[initial, 1])).ravel().tolist()
    first = np.zeros(32, np.int8)
    for site, bit in db.execute(FIRST, params).fetchall():
        first[site] = 2 * bit - 1
    if np.count_nonzero(first) != 7:
        raise ValueError("Expected seven distinct replies")
    site, code = (
        select(first, order, old, now, masks, arm, random) if fixed is None else fixed
    )
    bit = db.execute(LAST, (site, int(route[site, code]))).fetchone()[0]
    final = first.copy()
    final[site] = (2 * bit - 1) * (2 * code - 1)
    return first, site, code, bit, decide(final, old, now, masks)


def measure(bank):
    shape = (128, 6, 3, 4)
    rng = np.random.default_rng(940101)
    steps = np.stack([rng.permutation(72) for _ in range(128)])
    random = np.random.default_rng(940102).integers(7, size=128)
    episodes = bank["episodes"]
    axis = np.linalg.svd(
        episodes - episodes.mean(2, keepdims=True), full_matrices=False
    )[2][:, 0]
    group = (axis > 0) == (axis[:, :1] > 0)
    raw = {k: np.empty((*shape, 3), np.int64) for k in ("last", "code", "bit")}
    raw.update(
        wall=np.empty(shape, np.int64),
        cpu=np.empty(shape, np.int64),
        first=np.empty((*shape, 3, 32), np.int8),
        sign=np.empty((*shape, 3, 32), np.int8),
        order=np.empty((128, 8), np.int64),
        group=group,
        random=random,
        runOrder=steps,
    )

    def record(pos, result):
        for key, value in zip(
            ("first", "last", "code", "bit", "sign"), result, strict=True
        ):
            raw[key][pos] = value

    db = sqlite3.connect(":memory:")
    try:
        create(db)
        for i, stream in enumerate(steps):
            masks = np.stack((np.arange(32) < 16, group[i]))
            total, tie = bank["totals"][i], bank["tie"][i]
            order = rank(total, tie)[0]
            raw["order"][i] = order
            site = order[bank["damage"][i]]
            for step in stream:
                w, cause, arm = map(int, np.unravel_index(step, shape[1:]))
                key = (i, w, cause, arm)
                provision(db, bank["route"], bank["truth"][i, w], site, cause)
                args = db, bank["route"], total, tie, masks, arm, int(random[i])
                cpu = process_time_ns()
                start = perf_counter_ns()
                result = read_cache(*args)
                raw["wall"][key] = perf_counter_ns() - start
                raw["cpu"][key] = process_time_ns() - cpu
                record((*key, 0), result)
                plan = result[1:3]
                db.execute("SAVEPOINT repair")
                db.execute(REPAIR)
                record((*key, 1), read_cache(*args, fixed=plan))
                db.execute("ROLLBACK TO repair")
                db.execute("RELEASE repair")
                record((*key, 2), read_cache(*args, fixed=plan))
    finally:
        db.close()
    return raw


def main(dest):
    out = dest / m.file(9401, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9401,
            "registration": m.REG,
            "sources": [m.PINS[9400]],
            "seeds": [940101, 940102],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History, environment, cause, policy, phase and address. Physical eighth bit, code index, normalized first replies and selected direction. Wall and CPU ns only for initial cache reads and decision.",
        },
        measure(m.read(9400)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
