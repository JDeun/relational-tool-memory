"""R9175. Live voluntary ninth inspection with demand and a fixed observation cost."""

import platform
import sqlite3
import sys
from pathlib import Path
from time import perf_counter_ns, process_time_ns

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydemand_data as demand
import rtm_repair_memodayninth_data as ninth
import rtm_repair_memodayquerysign_data as source
from rtm_prefix_locks import PINS
from rtm_repair_memodaybeliefline_policy import world
from rtm_repair_memodayreadcost_measure import compile_policy, run
from rtm_repair_memodaytenantflip_policy import direction
from rtm_repair_memodaywal_route import discover
from rtm_repair_memodaywal_service import Service

REG = "7ed4d8e9e0cef18281a826c464bd2bbf3b73198d"
NAMES = ("measure", "score", "verify")
ARMS = ("stop", "weighted", "local", "selective")


def file(n, label):
    if n not in range(9175, 9178) or label != NAMES[n - 9175]:
        raise ValueError("Unknown demand timing study")
    return (
        io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaydemandcost-{label}.json"
    )


def read(n):
    return io.load(file(n, NAMES[n - 9175]), PINS[n])


def schedule():
    rng = np.random.default_rng(917504)
    seq = np.empty((64, 4, 64, 4), np.int8)
    for i, r, b in np.ndindex(64, 4, 16):
        base = rng.permutation(4)
        for j in range(4):
            seq[i, r, 4 * b + j] = np.roll(base, j)
    return seq


def build(table, plan, gain, rank_weight, arm):
    """Use the same three-wave dispatch and bit-packed decision format for all arms."""
    if arm == 0:
        return compile_policy(table, plan, 0), np.full(256, -1, np.int8)
    if arm not in (1, 2, 3):
        raise ValueError("Invalid decision policy")
    p = table["posterior"]
    scores = np.minimum(p, 1 - p) * rank_weight if arm == 2 else gain @ rank_weight
    scores = np.round(scores, 12)
    np.put_along_axis(scores, table["ranks"], -np.inf, axis=1)
    ranks = scores.argmax(1)
    if arm == 3:
        ranks[scores.max(1) <= 0.5] = -1
    options = {
        "choice": np.broadcast_to(ranks[:, None], (256, 4)),
        "after": plan["after"],
    }
    return compile_policy(table, options, 2 if arm == 3 else 1), ranks


def measure(table, plan, gain, bank):
    seq = schedule()
    obs = {k: np.empty(seq.shape, dtype=np.int64) for k in ("wall", "cpu", "counts")}
    obs["sequence"] = seq
    for k in ("sites", "bits"):
        obs[k] = np.full((*seq.shape, 9), -1, dtype=np.int8)
    obs["decision"] = np.empty((*seq.shape, 32), np.uint8)
    obs["choice"] = np.empty((64, 256, 4), np.int8)
    worlds = [world(9175000 + i) for i in range(64)]
    obs["change"] = np.stack([c for _, c in worlds])
    obs["order"] = np.stack([discover(h) for h, _ in worlds])
    obs["weight"] = np.ones((64, 32), int)
    obs["build"] = np.empty((64, 4), np.int64)
    obs["storage"] = np.empty((64, 4), np.int64)
    past = (direction(bank)[0, 0, ::2] > 0).astype(int)
    with Service(bank["left"][0, ::2], past) as db:
        for i, order in enumerate(obs["order"]):
            heavy = np.random.default_rng([917503, i]).permutation(32)[:4]
            obs["weight"][i, heavy] = 9
            ranked = obs["weight"][i, order] / 2
            policies = []
            for arm in range(4):
                begin = perf_counter_ns()
                compiled, choice = build(table, plan, gain, ranked, arm)
                obs["build"][i, arm] = perf_counter_ns() - begin
                obs["choice"][i, :, arm] = choice
                obs["storage"][i, arm] = sum(x.nbytes for x in compiled)
                policies.append(compiled)
            if i == 0:
                for idx in range(16):
                    db.stage(obs["change"][0, 0, idx])
                    for compiled in policies:
                        run(db, order, past, compiled)
            for r, j in np.ndindex(4, 64):
                db.stage(obs["change"][i, r, j])
                for arm in seq[i, r, j].tolist():
                    key = i, r, j, arm
                    policy = policies[arm]
                    c, w = process_time_ns(), perf_counter_ns()
                    answer, trace, replies = run(db, order, past, policy)
                    v, t = perf_counter_ns(), process_time_ns()
                    obs["wall"][key] = v - w
                    obs["cpu"][key] = t - c
                    obs["decision"][key] = answer
                    obs["counts"][key] = len(trace)
                    obs["sites"][key][: len(trace)] = trace
                    obs["bits"][key][: len(trace)] = replies
    return obs


def main(dest):
    out = dest / file(9175, "measure").name
    if out.exists() or out.with_suffix(".npz").exists():
        raise FileExistsError(out)
    result = measure(
        ninth.table.read(9128),
        ninth.read(9134),
        demand.read(9162)["gain"],
        source.read(9155),
    )
    io.save(
        out,
        {
            "run": 9175,
            "registration": REG,
            "sources": [PINS[k] for k in (9128, 9134, 9155, 9162)],
            "seeds": [9175000, 917503, 917504],
            "arms": ARMS,
            "regimes": ninth.table.REGIMES,
            "warmups": 16,
            "system": platform.system(),
            "machine": platform.machine(),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "sqlite": sqlite3.sqlite_version,
            "layout": "New histories, regimes, maps, methods. Independent live WAL reads. Per-request wall and process CPU duration ns. Eight or nine visits with -1 padding. Ninth rank by history, code and arm (-1 stops). Decision table compilation ns and retained dispatch bytes. Excludes publication, training, history discovery, the initial probability tables and model inference.",
        },
        result,
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]) if len(sys.argv) == 2 else io.ROOT)
