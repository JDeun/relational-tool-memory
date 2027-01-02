"""R9138. Measure three compiled live SQLite inspection paths in balanced order."""

import platform
import sqlite3
import sys
from itertools import permutations
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodayninth_data as prev
import rtm_repair_memodayreflect_data as source
from rtm_prefix_locks import PINS
from rtm_repair_memodaywal_route import discover
from rtm_repair_memodaywal_service import Service

REG = "c0a0d6f80b68132238e9fdffa5dcb7f32571f2ff"
NAMES = ("measure", "score", "verify")
ARMS = ("stop", "best", "selective")


def file(n, label):
    if n not in range(9138, 9141) or label != NAMES[n - 9138]:
        raise ValueError("Unknown read cost stage")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayreadcost-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9138]), PINS[n])


def schedule():
    rng = np.random.default_rng(913801)
    orders = np.array(list(permutations(range(3))), np.int8)
    out = np.empty((16, 4, 64, 3), np.int8)
    for i in range(16):
        out[i, :3] = rng.permutation(np.tile(orders, (32, 1))).reshape(3, 64, 3)
        out[i, 3] = rng.permutation(np.tile(orders, (11, 1)))[:64]
    return out


def compile_policy(table, plan, arm):
    """Keep one prefix tree and only the fixed policy's reachable leaves."""
    if arm not in range(3):
        raise ValueError("Unknown policy")
    waves = []
    for start, end in ((0, 3), (3, 6), (6, 8)):
        group = 1 << (8 - start)
        all_ranks = table["ranks"][:, start:end]
        selected = all_ranks[::group]
        if not np.array_equal(np.repeat(selected, group, axis=0), all_ranks):
            raise ValueError("An address depends on a future answer")
        waves.append(selected.astype(np.uint8))
    p = table["posterior"][:, None, :]
    if arm == 0:
        extra = np.empty(0, np.int8)
    else:
        ranks = plan["choice"][:, 0 if arm == 1 else 3]
        if np.any((ranks < (0 if arm == 1 else -1)) | (ranks >= 32)):
            raise ValueError("Bad last rank")
        extra = ranks.astype(np.int8)
        p = np.where(
            ranks[:, None, None] < 0,
            p,
            plan["after"][np.arange(256), ranks.clip(min=0)],
        )
    leaves = np.packbits(np.round(p, 12) > 0.5, axis=-1)
    return *waves, extra, leaves


def run(db, order, past, compiled):
    first, second, third, extra, leaves = compiled
    sites, bits = [], []
    code = 0
    for wave in (first, second, third):
        selection = order[wave[code]]
        responses = db.observe(selection, fresh=True)
        change = (past[selection] ^ responses).tolist()
        sites.extend(selection.tolist())
        bits.extend(change)
        for bit in change:
            code = 2 * code + bit
    branch = 0
    if extra.size and extra[code] >= 0:
        site = int(order[extra[code]])
        branch = int(db.observe([site], fresh=True)[0] ^ past[site])
        sites.append(site)
        bits.append(branch)
    out = np.empty(32, np.uint8)
    out[order] = np.unpackbits(leaves[code, branch])
    return out, sites, bits


def measure(table, plan, ref, codes):
    policies, build = [], []
    for a in range(3):
        begin = perf_counter_ns()
        policies.append(compile_policy(table, plan, a))
        build.append(perf_counter_ns() - begin)
    seq = schedule()
    wall = np.zeros(seq.shape, np.int64)
    cpu = np.zeros_like(wall)
    counts = np.zeros(seq.shape, np.int8)
    sites = np.full((*seq.shape, 9), -1, np.int8)
    bits = np.full_like(sites, -1)
    decision = np.empty((*seq.shape, 32), np.uint8)
    past = ref["past"]
    orders = [discover(row) for row in ref["history"]]
    with Service(codes, past) as db:
        for i in range(16):
            db.stage(ref["change"][0, 0, i])
            for policy in policies:
                run(db, orders[0], past, policy)
        for idx in np.ndindex(seq.shape[:-1]):
            db.stage(ref["change"][idx])
            order = orders[idx[0]]
            for arm in seq[idx].tolist():
                key = (*idx, arm)
                policy = policies[arm]
                before = process_time_ns()
                start = perf_counter_ns()
                answer, trace, data = run(db, order, past, policy)
                end = perf_counter_ns()
                after = process_time_ns()
                wall[key] = end - start
                cpu[key] = after - before
                decision[key] = answer
                counts[key] = len(trace)
                sites[key][: len(trace)] = trace
                bits[key][: len(data)] = data
    return {
        "wall": wall,
        "cpu": cpu,
        "sequence": seq,
        "decision": decision,
        "sites": sites,
        "bits": bits,
        "counts": counts,
        "build": np.array(build),
        "storage": np.array([sum(v.nbytes for v in policy) for policy in policies]),
    }


def main(dest):
    capture = measure(
        prev.table.read(9128),
        prev.read(9134),
        prev.read(9135),
        source.read(9119)["left"][0, ::2],
    )
    io.save(
        dest / file(9138, "measure").name,
        {
            "run": 9138,
            "registration": REG,
            "sources": [PINS[n] for n in (9119, 9128, 9134, 9135)],
            "arms": ARMS,
            "seed": 913801,
            "warmups_per_arm": 16,
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sqlite": sqlite3.sqlite_version,
            "layout": "Live SQLite reads plus digest of responses and all site decisions. Wall and process CPU ns per layout, regime, map, arm. Execution sequence by position. Trace padded with -1. Compilation ns from frozen probability inputs and resident array bytes per policy. Model, publication and historical ordering excluded.",
        },
        capture,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
