"""R9669. Time three lookup strategies with one common posterior table."""

import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodaycopyplan_data as m
import rtm_repair_memodayscalelog_data as source
from rtm_repair_memodaytwincache_data import generate
from rtm_repair_memodaytwincache_measure import GET, REPAIR


def inputs(route, seed=966901):
    bank = generate(route, seed)
    mask = np.random.default_rng(seed + 1).integers(2, size=(512, 32)).astype(bool)
    a, b = bank["cache"][:, 0], bank["cache"][:, 1]
    mid = np.where(mask[:, None, None, :], b, a)
    return {**bank, "mask": mask, "cache": np.stack((a, mid, b), axis=1)}


def policies(plan):
    rows = [tuple(x) for x in plan["states"].tolist()]
    if (
        len(set(rows)) != 294
        or plan["actions"].shape != (3, 294)
        or plan["posterior"].shape != (294, 6)
    ):
        raise ValueError("Incomplete policies")
    tables = [dict(zip(rows, a.tolist(), strict=True)) for a in plan["actions"]]
    belief = dict(zip(rows, plan["posterior"], strict=True))
    return tables, belief


def probe(query, old, order, table, belief):
    """Only observed replies, past directions and a fixed plan enter the policy."""
    classes = [0] * 32
    counts = [0] * 5
    transcript = []
    for _ in range(8):
        action = table[tuple(counts)]
        if action not in (0, 1, 2) or (action and not counts[action - 1]):
            raise ValueError("Infeasible read in the frozen policy")
        site = next(i for i in order if classes[i] == action)
        copy = int(action != 0)
        answer = query(copy, site)
        bit = int(answer != old[site])
        if action:
            counts[action - 1] -= 1
            label = 2 + action + bit
        else:
            label = 1 + bit
        classes[site] = label
        counts[label - 1] += 1
        transcript.append((site, copy, answer))
    return transcript, belief[tuple(counts)][classes]


def measure(bank, tables, belief, seed=966903):
    if len(tables) != 3 or tables[0].keys() != tables[1].keys():
        raise ValueError("Expected three policies on the same evidence states")
    size = len(bank["old"])
    shape = (size, 3, 2, 4, 3)
    raw = {key: np.empty((*shape, 8), np.int8) for key in ("site", "copy", "reply")}
    raw["prob"] = np.empty((*shape, 32))
    raw["ns"] = np.empty((*shape, 2), np.int64)
    rng = np.random.default_rng(seed)
    raw["schedule"] = (
        np.stack([rng.permutation(3) for _ in range(size * 24)])
        .reshape(*shape)
        .astype(np.int8)
    )
    code = bank["route"][:, 1].tolist()
    db = sqlite3.connect(":memory:")
    try:
        db.execute(
            "CREATE TABLE records(site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(site,code)) WITHOUT ROWID"
        )
        db.execute(
            "CREATE TABLE lookup(replica INTEGER,site INTEGER,code INTEGER,sign INTEGER,PRIMARY KEY(replica,site,code)) WITHOUT ROWID"
        )

        def query(rep, site):
            return db.execute(GET, (rep, site, code[site])).fetchone()[0]

        for i, shared, twin in np.ndindex(size, 3, 2):
            old = bank["old"][i].tolist()
            order = bank["order"][i].tolist()
            truth = bank["truth"][i, twin].tolist()
            faulty = bank["cache"][i, shared, twin].tolist()
            with db:
                db.executemany(
                    "INSERT OR REPLACE INTO records VALUES(?,?,?)",
                    [(s, code[s], truth[s]) for s in range(32)],
                )
                db.executemany(
                    "INSERT OR REPLACE INTO lookup VALUES(?,?,?,?)",
                    [(r, s, code[s], truth[s]) for r, s in np.ndindex(2, 32)],
                )
                for phase in range(4):
                    if phase == 1:
                        db.executemany(
                            "UPDATE lookup SET sign=? WHERE replica=? AND site=? AND code=?",
                            [
                                (faulty[r][s], r, s, code[s])
                                for r, s in np.ndindex(2, 32)
                            ],
                        )
                    elif phase == 2:
                        db.execute("SAVEPOINT repair")
                        db.execute(REPAIR)
                    elif phase == 3:
                        db.execute("ROLLBACK TO repair")
                        db.execute("RELEASE repair")
                    for arm in raw["schedule"][i, shared, twin, phase]:
                        idx = (i, shared, twin, phase, arm)
                        cpu = process_time_ns()
                        start = perf_counter_ns()
                        log, p = probe(query, old, order, tables[arm], belief)
                        raw["ns"][idx] = (
                            perf_counter_ns() - start,
                            process_time_ns() - cpu,
                        )
                        raw["site"][idx], raw["copy"][idx], raw["reply"][idx] = zip(
                            *log, strict=True
                        )
                        raw["prob"][idx] = p
        raw["pages"] = np.asarray(
            [
                db.execute("PRAGMA " + field).fetchone()[0]
                for field in ("page_count", "page_size")
            ]
        )
    finally:
        db.close()
    return raw


def main(dest):
    out = dest / m.file(9669, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    bank = inputs(source.read(9329)["route"])
    observed = measure(bank, *policies(m.read(9668)))
    m.io.save(
        out,
        m.meta(
            9669,
            [9329, 9668],
            "Paired histories, site copy draw, twin, phase and policy. Wall and process ns include the common probability lookup. No table construction in timing.",
            seed=966901,
            mask_seed=966902,
            order_seed=966903,
            policies=m.PLANS,
            sqlite=sqlite3.sqlite_version,
        ),
        {**bank, **observed},
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
