"""R9115. Save one wait by resolving the last inspection after four replies."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaywaves_policy as waves
from rtm_prefix_locks import PINS

REG = "aa0e35a61af31764484d96e009fbc193b15db11c"
NAMES = ("policy", "verify")


def file(n, label):
    if n not in range(9115, 9117) or NAMES[n - 9115] != label:
        raise ValueError("Unknown early wave result")
    return io.ROOT / f"rtm-autoresearch-{n}-prefix-repair-memodayearlywave-{label}.json"


def read(n):
    return io.load(file(n, NAMES[n - 9115]), PINS[n])


def inspect(past, groups, query):
    trace = []
    rounds = []

    def send(sites):
        batch = list(map(int, sites))
        if not 1 <= len(batch) <= 4:
            raise ValueError("Invalid concurrency")
        replies = query(batch)
        stage = 1 + max(rounds, default=0)
        changed = []
        for i, y in zip(batch, replies, strict=True):
            if y not in (0, 1):
                raise ValueError("Invalid diagnostic response")
            changed.append(int(y) ^ int(past[i]))
            trace.append((i, y))
            rounds.append(stage)
        return changed

    early = send(groups[:4, 0])
    remaining = groups[4:7, 0].tolist()
    if any(early):
        rest = send([*remaining, groups[early.index(1), 1]])
        heads = early + rest[:3]
        last = rest[3]
    else:
        heads = early + send(remaining)
        extra = groups[heads.index(1), 1] if any(heads) else groups[7, 0]
        last = send([extra])[0]
    decision = np.zeros(64, np.int8)
    if any(heads) and not last:
        for i, value in trace:
            decision[i] = int(past[i]) ^ int(value)
    else:
        decision[groups[:7]] = np.asarray(heads)[:, None]
        if not any(heads):
            decision[groups[7]] = last
    return decision, np.array(trace, np.int16), np.array(rounds, np.int8)


def run(obs):
    shape = obs["change"].shape[:-1]
    decision = np.empty((*shape, 64), np.int8)
    queries = np.empty((*shape, 8, 2), np.int16)
    stages = np.empty((*shape, 8), np.int8)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE service (id INTEGER PRIMARY KEY, action INTEGER NOT NULL)"
        )

        def query(sites):
            marks = ",".join("?" for _ in sites)
            rows = dict(
                db.execute(
                    f"SELECT id, action FROM service WHERE id IN ({marks})", sites
                )
            )
            return [rows[i] for i in sites]

        for loc in np.ndindex(shape):
            current = obs["past"] ^ obs["change"][loc]
            db.executemany(
                "INSERT OR REPLACE INTO service VALUES (?,?)",
                enumerate(current.tolist()),
            )
            decision[loc], queries[loc], stages[loc] = inspect(
                obs["past"], obs["groups"][loc[0]], query
            )
    return {"queries": queries, "decision": decision, "round": stages}


def report():
    return {
        "run": 9115,
        "registration": REG,
        "sources": [PINS[9109]],
        "layout": "Same worlds as R9109. At most four simultaneous observations. Eight (site, response) pairs, dispatch stages starting at one, and predictions of changes. Service held static across calls within an episode.",
    }, run(waves.read(9109))


if __name__ == "__main__":
    io.save(file(9115, "policy"), *report())
