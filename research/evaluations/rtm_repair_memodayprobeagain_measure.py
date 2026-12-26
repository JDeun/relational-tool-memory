"""R9353. Buy one more address or inspect a suspicious reply at equal cost."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayprobeagain_data as m

SQL = (
    "WITH q(site,code) AS (VALUES "
    + ",".join(["(?,?)"] * 7)
    + ") SELECT q.site,s.once_bit FROM q JOIN replies s USING(site,code)"
)
FINAL = "SELECT CASE WHEN ? THEN next_bit ELSE once_bit END FROM replies WHERE site=? AND code=?"


def setup(conn, route, truth, bad, condition):
    # Only this environment builder receives the fault location and current rule.
    correct = (truth[:, None] > 0) == np.arange(2)
    once = correct.copy()
    if condition:
        once[bad] = ~once[bad]
    later = once if condition == 2 else correct
    data = np.column_stack(
        (np.arange(32).repeat(2), route.ravel(), once.ravel(), later.ravel())
    )
    conn.executemany("INSERT OR REPLACE INTO replies VALUES(?,?,?,?)", data.tolist())


def rank(total, tie):
    recent = total[1]
    old = np.where(total[0] >= recent, 1, -1)
    now = np.where(recent == 0, old, np.sign(recent))
    return np.lexsort((tie, -np.abs(recent), now == old))[:8], old, now


def decide(conn, route, total, tie, masks, method, alternate):
    order, old, recent = rank(total, tie)
    initial = order[:7]
    params = np.column_stack((initial, route[initial, 1])).ravel().tolist()
    replies = conn.execute(SQL, params).fetchall()
    if len(replies) != 7:
        raise ValueError("Incomplete initial probes")
    first = np.zeros(32, np.int8)
    for a, b in replies:
        first[a] = 2 * b - 1
    vote = first * recent * (old != recent)
    chosen = 7
    if method:
        # Columns are full support and seven leave-one-out supports.
        v = vote[initial]
        contributions = np.where(
            masks[:, initial, None] == np.array([False, True]), v[None, :, None], 0
        )
        full = contributions.sum(1)
        omit = full[:, None] - contributions
        support = np.abs(omit).sum(2).max(0)
        if support.max() > np.abs(full).sum(1).max():
            chosen = int(alternate if method == 1 else support.argmax())
    site = int(order[chosen])
    bit = conn.execute(FINAL, (chosen < 7, site, int(route[site, 1]))).fetchone()[0]
    probe = first.copy()
    probe[site] = 2 * bit - 1
    vote = probe * recent * (old != recent)
    left = (vote * masks).sum(1)
    right = vote.sum() - left
    k = (np.abs(left) + np.abs(right)).argmax()
    picked = np.where(masks[k], left[k], right[k]) > 0
    return (
        site,
        first,
        probe,
        np.where(probe != 0, probe, np.where(picked, recent, old)),
    )


def measure(bank):
    shape = (128, 6, 3, 3)
    rng = np.random.default_rng(935301)
    run_order = np.stack([rng.permutation(54) for _ in range(128)])
    bad = np.random.default_rng(935302).integers(8, size=128)
    random = np.random.default_rng(935303).integers(7, size=128)
    centered = bank["episodes"] - bank["episodes"].mean(2, keepdims=True)
    axis = np.linalg.svd(centered, full_matrices=False)[2][:, 0]
    group = (axis > 0) == (axis[:, :1] > 0)
    out = {k: np.empty(shape, np.int64) for k in ("wall", "cpu", "last")}
    out.update(
        probe=np.empty((*shape, 32), np.int8), sign=np.empty((*shape, 32), np.int8)
    )
    first = np.zeros((128, 6, 3, 32), np.int8)
    order = np.empty((128, 8), np.int64)
    conn = sqlite3.connect(":memory:")
    route = bank["route"]
    try:
        conn.execute(
            "CREATE TABLE replies(site INTEGER,code INTEGER,once_bit INTEGER,next_bit INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        for i, stream in enumerate(run_order):
            masks = np.stack((np.arange(32) < 16, group[i]))
            total, tie = bank["totals"][i], bank["tie"][i]
            order[i] = rank(total, tie)[0]
            for step in stream:
                w, cond, arm = map(int, np.unravel_index(step, (6, 3, 3)))
                pos = i, w, cond, arm
                setup(conn, route, bank["truth"][i, w], order[i, bad[i]], cond)
                c = process_time_ns()
                t = perf_counter_ns()
                site, initial, probe, sign = decide(
                    conn, route, total, tie, masks, arm, random[i]
                )
                out["wall"][pos] = perf_counter_ns() - t
                out["cpu"][pos] = process_time_ns() - c
                out["last"][pos] = site
                out["probe"][pos] = probe
                out["sign"][pos] = sign
                if first[i, w, cond].any() and not np.array_equal(
                    first[i, w, cond], initial
                ):
                    raise ValueError("Different initial data")
                first[i, w, cond] = initial
    finally:
        conn.close()
    return out | {
        "order": order,
        "damage": bad,
        "random": random,
        "group": group,
        "first": first,
        "runOrder": run_order,
    }


def main(dest):
    out = dest / m.file(9353, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9353,
            "registration": m.REG,
            "sources": [m.PINS[9352]],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "seeds": [935301, 935302, 935303],
            "layout": "Stream, world, channel (clean, one wrong initial reply, same wrong reply on repeat), rule (new, conditional random, conditional targeted). Elapsed and CPU ns for ranking, seven replies, last decision, final reply and routing.",
        },
        measure(m.read(9352)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
