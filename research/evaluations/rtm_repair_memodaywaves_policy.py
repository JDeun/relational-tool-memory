"""R9109. Two query rounds. Never observe a response within a planned round."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydoublecheck_data as base
from rtm_prefix_locks import PINS
from rtm_repair_memodaydoublecheck_policy import simulate

REG = "2a911c2325f8f82cee17447952a35c200bfd57c9"
NAMES = ("policy", "score", "verify")


def file(n, label):
    if n not in range(9109, 9112) or label != NAMES[n - 9109]:
        raise ValueError("Unknown wave result")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodaywaves-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9109]), PINS[n])


def inspect(past, groups, query, k):
    if k not in range(1, 8):
        raise ValueError("Need two nonempty rounds")
    trace = []
    answers = [[] for _ in range(8)]

    def wave(plan):
        sites = [int(groups[j, m]) for j, m in plan]
        replies = query(sites)
        for (g, _), i, value in zip(plan, sites, replies, strict=True):
            if value not in (0, 1):
                raise ValueError("Nonbinary response")
            answers[g].append(int(value) ^ int(past[i]))
            trace.append((i, value))

    wave([(g, 0) for g in range(k)])
    first = next((g for g in range(k) if answers[g][0]), None)
    plan = [] if first is None else [(first, 1)]
    plan.extend([(g, 0) for g in range(k, 8 - len(plan))])
    wave(plan)
    if len({i for i, v in trace}) != 8:
        raise ValueError("Need eight distinct responses")
    conflict = any(len(set(a)) > 1 for a in answers)
    out = np.zeros(64, dtype=np.int8)
    for g, row in enumerate(answers):
        if row:
            if conflict:
                out[groups[g, : len(row)]] = row
            else:
                out[groups[g]] = row[0]
    return out, np.asarray(trace, dtype=np.int16)


def run(obs):
    past = obs["past"]
    shape = obs["change"].shape[:-1]
    queries = np.empty((*shape, 7, 8, 2), np.int16)
    decision = np.empty((*shape, 7, 64), np.int8)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE service (id INTEGER PRIMARY KEY, action INTEGER NOT NULL)"
        )

        def query(sites):
            sql = (
                "SELECT id, action FROM service WHERE id IN ("
                + ",".join("?" for _ in sites)
                + ")"
            )
            result = dict(db.execute(sql, sites))
            return [result[i] for i in sites]

        for loc in np.ndindex(shape):
            current = past ^ obs["change"][loc]
            db.executemany(
                "INSERT OR REPLACE INTO service VALUES (?,?)",
                enumerate(current.tolist()),
            )
            for j in range(7):
                key = (*loc, j)
                decision[key], queries[key] = inspect(
                    past, obs["groups"][loc[0]], query, j + 1
                )
    return {"queries": queries, "decision": decision}


def report():
    worlds = [base.world(9109000 + w) for w in range(256)]
    obs = {k: np.stack([row[k] for row in worlds]) for k in worlds[0]}
    obs["past"] = base.read(9092)["past"]
    controls = simulate(obs, base.read(9093))
    return {
        "run": 9109,
        "registration": REG,
        "sources": [PINS[9092], PINS[9093]],
        "seed": 9109000,
        "layout": "Fresh worlds, probabilities, common/independent twins, first width 1 through 7, then eight (site, binary reply) records or decisions per 64 sites. Two SQL IN queries per plan. Reference serial decisions and responses follow R9094.",
    }, obs | run(obs) | {
        "serial": controls["decision"],
        "transcript": controls["queries"],
    }


if __name__ == "__main__":
    io.save(file(9109, "policy"), *report())
