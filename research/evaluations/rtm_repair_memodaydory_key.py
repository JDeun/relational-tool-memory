"""Blinded eight-query SQLite test of keys that may break cache replication."""

import argparse
import json
import resource
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
from rtm_prefix_locks import PINS
from rtm_repair_memodaycopyplan_measure import inputs, policies
from rtm_repair_memodaytwincache_measure import GET, REPAIR

META = {
    "registration": "790cc95b816a9a7309353789a8d08dfae384c235",
    "sources": [PINS[9329], PINS[9668]],
    "language": "1138d23869d7d6a80da81a7a8858a0569784eee95e5bccecfde4484790a5ad51",
    "seeds": list(range(977201, 977206)),
    "arms": ["ordinary", "random", "prior", "permuted", "current", "both"],
    "links": ["persist", "independent", "flipped", "noop"],
    "layout": "history, link, copy rate, twin, phase, arm, query/site. replica 0 first, 1 ordinary repeat, 2 A, 3 B. ns records wall and process per eight reads. RSS in bytes for the capture process.",
}


def past(n, seed):
    if n < 2:
        raise ValueError("Placebo needs another history")
    rng = np.random.default_rng(seed)

    def coin():
        return rng.integers(2, size=n, dtype=np.int8)

    key = coin()
    e = rng.choice([1, 12], size=(n, 8, 1))
    rho = rng.integers(3, size=(n, 8, 1))
    first, second = rng.integers(32, size=(2, n, 8, 2)) < e
    shared = rng.integers(2, size=(n, 8, 2)) < rho
    refresh = rng.integers(4, size=(n, 8, 2)) < 3
    effective = key[:, None, None] == np.arange(2)
    copy = shared & ~(effective & refresh)
    answers = np.stack([first, np.where(copy, first, second)], axis=-1)
    count = (answers[..., 0] != answers[..., 1]).sum(1, dtype=np.int8)
    tie, random, independent = coin(), coin(), coin()
    prefer = np.where(
        count[:, 0] == count[:, 1], tie, count[:, 1] > count[:, 0]
    ).astype(np.int8)
    perm = rng.permutation(n)
    while (perm == np.arange(n)).any():
        perm = rng.permutation(n)
    initial = np.stack(
        [np.full(n, -1, np.int8), random, prefer, prefer[perm], random, prefer], axis=-1
    )
    current = np.stack([key, independent, 1 - key, np.full(n, -1, np.int8)], axis=-1)
    return {
        "episodes": answers,
        "count": count,
        "tie": tie,
        "initial": initial,
        "effective": current,
        "permutation": perm,
    }


def bank_for(route):
    bank = inputs(route, META["seeds"][0])
    n = len(bank["old"])
    bank.update(past(n, META["seeds"][2]))
    bank["refresh"] = (
        np.random.default_rng(META["seeds"][3]).integers(4, size=(n, 32)) < 3
    )
    return bank


def replicas(bank, i, link, copy, twin):
    pair = bank["cache"][i, copy, twin]
    repeat = pair[1]
    rows = np.stack((pair[0], repeat, repeat, repeat))
    key = bank["effective"][i, link]
    if key >= 0:
        mask = bank["refresh"][i]
        rows[2 + key, mask] = bank["cache"][i, 0, twin, 1, mask]
    return rows


def decide(query, old, order, policy, start, mode):
    """Only the starting key, previous signs, a compiled policy and replies."""
    action, key, flip = policy
    node = 1
    state = [0] * 32
    log = []
    for _ in range(8):
        a = action[node]
        site = next(s for s in order if state[s] == a)
        replica = 0 if a == 0 else (1 if start == -1 else 2 + (start ^ key[mode][node]))
        reply = query(replica, site)
        log.append((site, replica, reply))
        bit = int(reply != old[site])
        state[site] = (1 + bit) if not a else (2 + a + bit)
        node = 2 * node + bit
    change = flip[node - 256]
    return log, [-s if change[c] else s for s, c in zip(old, state, strict=True)]


def measure(bank, plan):
    modes = (0, 0, 0, 0, 1, 2)
    n = len(bank["old"])
    shape = (n, 4, 3, 2, 4, 6)
    raw = {k: np.empty((*shape, 8), np.int8) for k in ("site", "replica", "reply")}
    raw["pred"] = np.empty((*shape, 32), np.int8)
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(META["seeds"][4])
    raw["schedule"] = rng.permuted(
        np.broadcast_to(np.arange(6, dtype=np.int8), shape), axis=-1
    )
    policy = tuple(plan[k].tolist() for k in ("action", "key", "flip"))
    codes = bank["route"][:, 1].tolist()
    addresses = list(np.ndindex(4, 32))
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE records(site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        db.execute(
            "CREATE TABLE lookup(replica INTEGER,site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(replica,site,code)) WITHOUT ROWID"
        )

        def query(rep, site):
            return db.execute(GET, (rep, site, codes[site])).fetchone()[0]

        for i, link, copy, twin in np.ndindex(n, 4, 3, 2):
            old = bank["old"][i].tolist()
            order = bank["order"][i].tolist()
            starts = bank["initial"][i].tolist()
            truth = bank["truth"][i, twin].tolist()
            bad = replicas(bank, i, link, copy, twin).tolist()
            with db:
                db.executemany(
                    "INSERT OR REPLACE INTO records VALUES(?,?,?)",
                    [(s, codes[s], truth[s]) for s in range(32)],
                )
                db.executemany(
                    "INSERT OR REPLACE INTO lookup VALUES(?,?,?,?)",
                    [(r, s, codes[s], truth[s]) for r, s in addresses],
                )
                for phase in range(4):
                    if phase == 1:
                        db.executemany(
                            "UPDATE lookup SET sign=? WHERE replica=? AND site=? AND code=?",
                            [(bad[r][s], r, s, codes[s]) for r, s in addresses],
                        )
                    elif phase == 2:
                        db.execute("SAVEPOINT repair")
                        db.execute(REPAIR)
                    elif phase == 3:
                        db.execute("ROLLBACK TO repair")
                        db.execute("RELEASE repair")
                    row = (i, link, copy, twin, phase)
                    for arm in raw["schedule"][row].tolist():
                        idx = (*row, arm)
                        cpu = process_time_ns()
                        start = perf_counter_ns()
                        log, pred = decide(
                            query, old, order, policy, starts[arm], modes[arm]
                        )
                        raw["ns"][idx] = (
                            perf_counter_ns() - start,
                            process_time_ns() - cpu,
                        )
                        raw["site"][idx], raw["replica"][idx], raw["reply"][idx] = zip(
                            *log, strict=True
                        )
                        raw["pred"][idx] = pred
        raw["pages"] = np.array(
            [
                db.execute("PRAGMA " + s).fetchone()[0]
                for s in ("page_count", "page_size")
            ]
        )
    finally:
        db.close()
    return raw


def source():
    from rtm_repair_memodaycopyplan_data import read
    from rtm_repair_memodayscalelog_data import read as history

    tables, belief = policies(read(9668))
    return history(9329)["route"], tables[1], belief


def capture(folder):
    from rtm_repair_memodaydory_keyplan import compile_plan

    path = folder / "key.json"
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    route, table, belief = source()
    plan = compile_plan(table, belief)
    bank = bank_for(route)
    raw = measure(bank, plan)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * (
        1 if sys.platform == "darwin" else 1024
    )
    io.save(
        path,
        {**META, "sqlite": sqlite3.sqlite_version, "peakBytesBeforeSave": rss},
        {**plan, **bank, **raw},
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["freeze", "verify"])
    p.add_argument("folder", type=Path)
    p.add_argument("digest", nargs="?")
    args = p.parse_args()
    if args.mode == "freeze":
        capture(args.folder)
    else:
        from rtm_repair_memodaydory_keyscore import report

        print(
            json.dumps(
                report(args.folder, args.digest), sort_keys=True, allow_nan=False
            )
        )
