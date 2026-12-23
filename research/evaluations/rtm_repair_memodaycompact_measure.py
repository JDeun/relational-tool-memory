"""R9417. Compare one shared preparation and two exact new-site implementations."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaycompact_data as m
from rtm_repair_memodayblindmirror_measure import build as build_cache
from rtm_repair_memodaycompact_kernel import compile_new
from rtm_repair_memodayeighthvalue_fit import rank
from rtm_repair_memodaymirrorprobe_measure import (
    FIRST,
    LAST,
    REPAIR,
    create,
)
from rtm_repair_memodayplanlookup_measure import read_cache as reference
from rtm_repair_memodayplanlookup_plan import choose, table

BITS = 1 << np.arange(7)


def read_cache(db, route, total, tie, masks, arm, action, votes, packed, fixed=None):
    """Use the same eighth site after repairs, conditioning on the new prefix."""
    if arm in (0, 1, 2):
        return reference(db, route, total, tie, masks, arm, action, votes, fixed=fixed)
    if arm != 3:
        raise ValueError("Unknown method")
    order, old, _ = rank(total, tie)
    initial = order[:7]
    params = np.column_stack((initial, route[initial, 1])).ravel().tolist()
    first = np.zeros(32, np.int8)
    for site, bit in db.execute(FIRST, params).fetchall():
        first[site] = 2 * bit - 1
    if np.count_nonzero(first) != 7:
        raise ValueError("Expected seven distinct replies")
    prefix = int((first[initial] != old[initial]) @ BITS)
    site = int(order[7])
    if fixed is not None and fixed != (site, 1):
        raise ValueError("Changing the eighth query during correction")
    bit = db.execute(LAST, (site, int(route[site, 1]))).fetchone()[0]
    word = prefix + 128 * int(2 * bit - 1 != old[site])
    sign = np.unpackbits(packed[word], bitorder="little").astype(np.int8) * 2 - 1
    return first, site, 1, bit, sign


def groups(episodes):
    axis = np.linalg.svd(
        episodes - episodes.mean(1, keepdims=True), full_matrices=False
    )[2][0]
    return np.stack((np.arange(32) < 16, (axis > 0) == (axis[0] > 0)))


def prepare(total, tie, masks, compact, *, use_set=False):
    order, old, now = rank(total, tie)
    if compact:
        return compile_new(old, now, order, masks, use_set=use_set)
    votes = table(old, now, order, masks)
    return choose(votes), votes


def timed(fn, *args):
    cpu = process_time_ns()
    start = perf_counter_ns()
    result = fn(*args)
    return result, (perf_counter_ns() - start, process_time_ns() - cpu)


def verify_full(tie, total, votes, packed):
    order, old, _ = rank(total, tie)
    words = np.arange(256)
    marginal = votes[words % 128, 7, ((words < 128) == (old[order[7]] > 0)).astype(int)]
    positive = (marginal > 0) | ((marginal == 0) & (old > 0))
    np.testing.assert_array_equal(
        np.unpackbits(packed, axis=1, bitorder="little"), positive
    )


def measure(bank):
    shape = (128, 6, 5, 4)
    rng = np.random.default_rng(941701)
    steps = np.stack([rng.permutation(120) for _ in range(128)])
    builds = np.random.default_rng(941702).integers(2, size=128)
    raw = {k: np.empty((*shape, 3), np.int64) for k in ("last", "code", "bit")}
    raw.update(
        wall=np.empty(shape, np.int64),
        cpu=np.empty(shape, np.int64),
        first=np.empty((*shape, 3, 32), np.int8),
        sign=np.empty((*shape, 3, 32), np.int8),
        order=np.empty((128, 8), np.int64),
        group=np.empty((128, 32), bool),
        packed=np.empty((128, 256, 4), np.uint8),
        buildOrder=builds,
        prep=np.empty((128, 3, 2), np.int64),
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
            total, tie = bank["totals"][i], bank["tie"][i]
            masks, raw["prep"][i, 0] = timed(groups, bank["episodes"][i])
            raw["group"][i] = masks[1]
            for mode in (builds[i], 1 - builds[i]):
                output, raw["prep"][i, mode + 1] = timed(
                    prepare, total, tie, masks, mode
                )
                if mode:
                    packed = output
                else:
                    action, votes = output
                del output
            raw["packed"][i] = packed
            verify_full(tie, total, votes, packed)
            order = rank(total, tie)[0]
            raw["order"][i] = order
            site = order[bank["damage"][i]]
            for step in stream:
                w, cause, arm = map(int, np.unravel_index(step, shape[1:]))
                key = i, w, cause, arm
                build_cache(db, bank["route"], bank["truth"][i, w], site, cause)
                args = db, bank["route"], total, tie, masks, arm, action, votes, packed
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
            del args, votes, action, packed
    finally:
        db.close()
    return raw


def main(dest):
    out = dest / m.file(9417, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    raw = measure(m.read(9416))
    m.io.save(
        out,
        {
            "run": 9417,
            "registration": m.REG,
            "sources": [m.PINS[9416]],
            "seeds": [941701, 941702],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "layout": "History, world, cause, arm, phase and site. Original new, original strict mirror, full table always new, packed always new. Prep by history, shared group or additional full or additional compressed, then wall and CPU ns. Timed per request from rank through two SQL and decision. Repair, verification and rollback outside timers. Full and compact outputs checked at every possible eight-bit observation.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
