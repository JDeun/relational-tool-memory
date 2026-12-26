"""R9357. Check a reply only when one omission resolves all contradictions."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayuniquereply_data as m
from rtm_repair_memodayprobeagain_measure import FINAL, SQL, rank, setup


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
        original = np.abs(full).sum(1).max()
        if method == 3:
            if support.max() > original:
                chosen = int(support.argmax())
        elif (
            original < 6
            and np.count_nonzero(v) == 7
            and np.count_nonzero(support == 6) == 1
        ):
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


def measure(bank, seed=935701):
    shape = (128, 6, 3, 4)
    rng = np.random.default_rng(seed)
    run_order = np.stack([rng.permutation(72) for _ in range(128)])
    bad = np.random.default_rng(seed + 1).integers(8, size=128)
    random = np.random.default_rng(seed + 2).integers(7, size=128)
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
                w, cond, arm = map(int, np.unravel_index(step, (6, 3, 4)))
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
    out = dest / m.file(9357, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    m.io.save(
        out,
        {
            "run": 9357,
            "registration": m.REG,
            "sources": [m.PINS[9356]],
            "sqlite": sqlite3.sqlite_version,
            "python": platform.python_version(),
            "seeds": [935701, 935702, 935703],
            "layout": "Stream, world, channel (clean, one wrong initial reply, same wrong reply on repeat), rule (new, strict random, strict targeted, previous targeted). Elapsed and CPU ns for ranking, seven replies, last decision, final reply and routing.",
        },
        measure(m.read(9356)),
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else m.io.ROOT)
