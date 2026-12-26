"""R9257. Give each ninth intervention policy its own 3+3+2+1 SQLite probes."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_repair_memodayactionpick_data as d
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodayreadcost_measure import compile_policy
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_service import Service


def choose(table, gain, demand, limit):
    if (
        demand.shape != (32,)
        or limit.shape != (32,)
        or not (demand > 0).all()
        or not ((limit >= 0) & (limit <= 16)).all()
    ):
        raise ValueError("Invalid per-rank weights")
    weight = demand * limit if limit.any() else demand
    scores = np.round(gain @ weight, 12)
    np.put_along_axis(scores, table["ranks"], -np.inf, axis=1)
    return scores.argmax(1)


def schedule():
    rng = np.random.default_rng(925704)
    return np.array([rng.permutation(7) for _ in range(64 * 4 * 64)], np.int8).reshape(
        64, 4, 64, 7
    )


class Queries:
    def __init__(self, db):
        self.db = db
        self.calls = 0

    def observe(self, sites, *, fresh):
        if self.calls >= 4 or not fresh or len(sites) != (3, 3, 2, 1)[self.calls]:
            raise ValueError("SQL schedule violated")
        self.calls += 1
        return self.db.observe(sites, fresh=True)


def measure(public, table, plan, gain, bank):
    from rtm_repair_memodayreadcost_measure import run

    seq = schedule()
    raw = {
        "sequence": seq,
        "wall": np.empty(seq.shape, np.int64),
        "cpu": np.empty(seq.shape, np.int64),
        "build": np.empty((64, 7), np.int64),
        "choice": np.empty((64, 7, 256), np.int8),
        "calls": np.empty(seq.shape, np.int8),
        "sites": np.empty((*seq.shape, 9), np.int8),
        "bits": np.empty((*seq.shape, 9), np.int8),
        "decision": np.empty((*seq.shape, 32), np.uint8),
        "early": np.empty((64, 4, 64, 32), np.uint8),
        "change": np.empty((64, 4, 64, 32), np.int8),
    }
    past = (direction(bank)[0, 0, ::2] > 0).astype(int)
    with Service(bank["left"][0, ::2], past) as db:
        for i, order in enumerate(public["order"]):
            policies = []
            for arm in range(7):
                t = perf_counter_ns()
                limit = public["limit"][arm - 1, order] if arm else np.ones(32, int)
                ranks = choose(table, gain, public["weight"][i, order], limit)
                opts = {
                    "choice": np.broadcast_to(ranks[:, None], (256, 4)),
                    "after": plan["after"],
                }
                policies.append(compile_policy(table, opts, 1))
                raw["build"][i, arm] = perf_counter_ns() - t
                raw["choice"][i, arm] = ranks
            history, changes = world(9257000 + i)
            np.testing.assert_array_equal(history, public["history"][i])
            raw["change"][i] = changes
            if i == 0:
                for flip in changes[0, :16]:
                    db.stage(flip)
                    for path in policies:
                        run(Queries(db), order, past, path)
            for reg, j in np.ndindex(4, 64):
                db.stage(changes[reg, j])
                for arm in seq[i, reg, j]:
                    key = i, reg, j, arm
                    query = Queries(db)
                    path = policies[arm]
                    t, c = perf_counter_ns(), process_time_ns()
                    result, sites, bits = run(query, order, past, path)
                    raw["cpu"][key] = process_time_ns() - c
                    raw["wall"][key] = perf_counter_ns() - t
                    raw["sites"][key], raw["bits"][key] = sites, bits
                    raw["decision"][key] = result
                    raw["calls"][key] = query.calls
            code = raw["bits"][i, :, :, 0, :8] @ (1 << np.arange(7, -1, -1))
            raw["early"][i] = (
                np.round(table["posterior"][code], 12)[..., np.argsort(order)] > 0.5
            )
            if i % 16 == 15:
                print("Histories", i + 1, flush=True)
    return raw


def main(dest):
    out = dest / d.file(9257, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    raw = measure(
        d.read(9256),
        d.b.ninth.table.read(9128),
        d.b.ninth.read(9134),
        d.b.demand.read(9162)["gain"],
        d.center.read(9251),
    )
    d.io.save(
        out,
        {
            "run": 9257,
            "registration": d.REG,
            "sources": [d.PINS[n] for n in (9128, 9134, 9162, 9251, 9256)],
            "policies": ("demand", *d.ARMS[:-1]),
            "seed": 925704,
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "warmups": 16,
            "layout": "Each policy queries the service separately, four SQL calls / nine sites. Build and query times in ns. Decision uses its own transcript. Early reconstructs the common first eight observations.",
        },
        raw,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else d.io.ROOT)
