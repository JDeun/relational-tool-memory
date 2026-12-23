"""R9405. Repeat each cache policy from both initial code orientations."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayblindmirror_data as m
from rtm_repair_memodayeighthvalue_fit import decide, rank
from rtm_repair_memodaymirrorprobe_measure import (
    FIRST,
    LAST,
    REPAIR,
    create,
    provision,
    select,
)


def build(db, route, base, site, cause):
    if cause in (0, 1, 2):
        provision(db, route, base, site, cause)
    elif cause == 3:
        # Swapping both the physical keys and the relation leaves the
        # authoritative table unchanged but moves the fault to code zero.
        provision(db, route[:, ::-1], -base, site, 1)
    elif cause == 4:
        provision(db, route, base, site, 1)
        db.execute(REPAIR)
    else:
        raise ValueError("Unknown cause")


def read_cache(db, route, total, tie, masks, arm, random, fixed=None):
    order, old, now = rank(total, tie)
    initial = order[:7]
    first_code = int(arm < 4)
    params = np.column_stack((initial, route[initial, first_code])).ravel().tolist()
    first = np.zeros(32, np.int8)
    for site, bit in db.execute(FIRST, params).fetchall():
        first[site] = (2 * first_code - 1) * (2 * bit - 1)
    if np.count_nonzero(first) != 7:
        raise ValueError("Expected seven distinct replies")
    if fixed is None:
        site, same = select(first, order, old, now, masks, arm % 4, random)
        code = first_code if same else 1 - first_code
    else:
        site, code = fixed
    bit = db.execute(LAST, (site, int(route[site, code]))).fetchone()[0]
    final = first.copy()
    final[site] = (2 * bit - 1) * (2 * code - 1)
    return first, site, code, bit, decide(final, old, now, masks)


def measure(bank):
    shape = (128, 6, 5, 8)
    rng = np.random.default_rng(940501)
    steps = np.stack([rng.permutation(240) for _ in range(128)])
    random = np.random.default_rng(940502).integers(7, size=128)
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
                build(db, bank["route"], bank["truth"][i, w], site, cause)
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
    out = dest / m.file(9405, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9405,
            "registration": m.REG,
            "sources": [m.PINS[9404]],
            "seeds": [940501, 940502],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History, environment, five causes, eight policies, phase and address. First four policies start with code one and last four with zero. Physical eighth bit, code index, normalized first replies and selected direction. Wall and CPU ns only for initial cache reads and decision.",
        },
        measure(m.read(9404)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
