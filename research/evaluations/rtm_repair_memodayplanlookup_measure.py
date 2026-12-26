"""R9413. Run seven cache reads and one fixed-budget intervention per policy."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayplanlookup_data as m
from rtm_repair_memodayblindmirror_measure import build as build_cache
from rtm_repair_memodayeighthvalue_fit import rank
from rtm_repair_memodaymirrorprobe_measure import (
    FIRST,
    LAST,
    REPAIR,
    create,
)
from rtm_repair_memodaymirrorprobe_measure import (
    read_cache as reference,
)

BITS = 1 << np.arange(7)


def read_cache(db, route, total, tie, masks, arm, action, votes, fixed=None):
    """Use the same eighth site after repairs, conditioning on the new prefix."""
    if arm in (0, 1):
        return reference(db, route, total, tie, masks, 2 * arm, 0, fixed=fixed)
    if arm not in (2, 3):
        raise ValueError("Unknown policy")
    order, old, _ = rank(total, tie)
    initial = order[:7]
    params = np.column_stack((initial, route[initial, 1])).ravel().tolist()
    first = np.zeros(32, np.int8)
    for site, bit in db.execute(FIRST, params).fetchall():
        first[site] = 2 * bit - 1
    if np.count_nonzero(first) != 7:
        raise ValueError("Expected seven distinct replies")
    prefix = int((first[initial] != old[initial]) @ BITS)
    if fixed is None:
        j = 7 if arm == 2 else int(action[prefix])
        site, code = int(order[j]), int(j == 7)
    else:
        site, code = fixed
        j = int(np.flatnonzero(order == site).item())
        if code != int(j == 7):
            raise ValueError("Unexpected fixed intervention code")
    bit = db.execute(LAST, (site, int(route[site, code]))).fetchone()[0]
    normalized = (2 * bit - 1) * (2 * code - 1)
    margin = votes[prefix, j, int(normalized > 0)]
    sign = np.where(margin == 0, old, np.sign(margin))
    return first, site, code, bit, sign


def measure(bank, plan):
    shape = (128, 6, 5, 4)
    rng = np.random.default_rng(941301)
    steps = np.stack([rng.permutation(120) for _ in range(128)])
    action, votes = plan["action"], plan["total"]
    if (
        action.shape != (128, 128)
        or action.dtype != np.int8
        or action.min() < 0
        or action.max() > 7
        or votes.shape != (128, 128, 8, 2, 32)
        or votes.dtype != np.int64
    ):
        raise ValueError("Malformed action or decision table")
    raw = {k: np.empty((*shape, 3), np.int64) for k in ("last", "code", "bit")}
    raw.update(
        wall=np.empty(shape, np.int64),
        cpu=np.empty(shape, np.int64),
        first=np.empty((*shape, 3, 32), np.int8),
        sign=np.empty((*shape, 3, 32), np.int8),
        order=plan["order"],
        group=plan["group"],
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
            masks = np.stack((np.arange(32) < 16, plan["group"][i]))
            total, tie = bank["totals"][i], bank["tie"][i]
            order = rank(total, tie)[0]
            if not np.array_equal(order, plan["order"][i]):
                raise ValueError("Plan does not match the observed source order")
            site = order[bank["damage"][i]]
            for step in stream:
                w, cause, arm = map(int, np.unravel_index(step, shape[1:]))
                key = i, w, cause, arm
                build_cache(db, bank["route"], bank["truth"][i, w], site, cause)
                args = db, bank["route"], total, tie, masks, arm, action[i], votes[i]
                cpu = process_time_ns()
                start = perf_counter_ns()
                result = read_cache(*args)
                raw["wall"][key] = perf_counter_ns() - start
                raw["cpu"][key] = process_time_ns() - cpu
                record((*key, 0), result)
                fixed = result[1:3]
                db.execute("SAVEPOINT repair")
                db.execute(REPAIR)
                record((*key, 1), read_cache(*args, fixed=fixed))
                db.execute("ROLLBACK TO repair")
                db.execute("RELEASE repair")
                record((*key, 2), read_cache(*args, fixed=fixed))
    finally:
        db.close()
    return raw


def main(dest):
    from rtm_repair_memodayplanlookup_plan import build

    out = dest / m.file(9413, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank, plan = m.read(9411), m.read(9412)
    # One build for all histories, with no warmup, I/O or verification in the timer.
    cpu_start = process_time_ns()
    start = perf_counter_ns()
    rebuilt = build(bank)
    wall = perf_counter_ns() - start
    cpu = process_time_ns() - cpu_start
    if rebuilt.keys() != plan.keys():
        raise ValueError("Plan fields changed on rebuild")
    for key in plan:
        np.testing.assert_array_equal(rebuilt[key], plan[key], strict=True, err_msg=key)
    del rebuilt
    raw = measure(bank, plan)
    raw["buildNs"] = np.array([wall, cpu], np.int64)
    m.io.save(
        out,
        {
            "run": 9413,
            "registration": m.REG,
            "sources": [m.PINS[9411], m.PINS[9412]],
            "seeds": [941301],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History, environment, cause, policy, phase and address. New and strict mirror with original decisions, new and planned with Bayesian decisions. Code one first. Physical eighth bit and code, signed first replies and final directions. Initial ranking, both cache queries and prediction in wall and CPU ns, excluding plan construction, repair and rollback. buildNs records wall then CPU ns for one unprimed plan build including ranking and group inference for all 128 histories, excluding file loading and verification.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
