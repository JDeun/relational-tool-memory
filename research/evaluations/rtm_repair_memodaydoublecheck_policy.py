"""R9094. Compare four active inspection protocols with eight calls each."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodaydoublecheck_data as data


def index(fit):
    return {
        tuple(s): (int(a), w)
        for s, a, w in zip(fit["states"], fit["action"], fit["posterior"], strict=True)
    }


def inspect(past, groups, table, probe, arm):
    if arm not in (0, 1, 2, 3):
        raise ValueError("Unknown allocation")
    history = [[] for _ in range(8)]
    checked = []
    conflict = False
    confirm = -1
    for k in range(8):
        state = [sum(1 if x else -1 for x in row) for row in history]
        if arm == 0 and not conflict:
            action = table[tuple(sorted(state))][0]
            j = state.index(action)
        elif arm == 3 and confirm >= 0 and len(history[confirm]) == 1:
            j = confirm
        else:
            j = next(m for m, row in enumerate(history) if not row)
        i = int(groups[j, len(history[j])])
        value = probe(i)
        changed = value ^ int(past[i])
        if arm == 3 and changed and confirm < 0 and k < 7:
            confirm = j
        if history[j] and changed != history[j][0]:
            conflict = True
        history[j].append(changed)
        checked.append((i, value))
    out = np.zeros(64, int)
    if arm == 0 and not conflict:
        final = tuple(sorted(sum(1 if bit else -1 for bit in row) for row in history))
        w = table[final][1]
        for j, row in enumerate(history):
            if row and w * row[0] + (1 - w) * 0.25 > 0.5:
                out[groups[j]] = 1
    if arm == 1 or (arm == 3 and confirm >= 0 and not conflict):
        for j, row in enumerate(history):
            if row:
                out[groups[j]] = row[0]
    for i, value in checked:
        out[i] = int(past[i]) ^ value
    return out, checked


def simulate(obs, fit):
    table = index(fit)
    past = obs["past"]
    shape = obs["change"].shape[:-1]
    decision = np.zeros((*shape, 5, 64), np.int8)
    queries = np.zeros((*shape, 4, 8, 2), np.int16)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE service (id INTEGER PRIMARY KEY, allow_positive INTEGER NOT NULL)"
        )

        def probe(i):
            return db.execute(
                "SELECT allow_positive FROM service WHERE id=?", (i,)
            ).fetchone()[0]

        for w, h, r in np.ndindex(shape):
            primary = past ^ obs["change"][w, h, r]
            db.executemany(
                "INSERT OR REPLACE INTO service VALUES (?,?)",
                enumerate(primary.tolist()),
            )
            for arm in range(4):
                decision[w, h, r, arm], queries[w, h, r, arm] = inspect(
                    past, obs["groups"][w], table, probe, arm
                )
    return {"queries": queries, "decision": decision}


def report():
    return {
        "run": 9094,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in (9092, 9093)],
        "arms": data.ARMS[:5],
        "layout": "Queries record (site, current positive output). Predicted changes computed from registered fingerprints, prior bits, and this arm's eight replies only.",
    }, simulate(data.read(9092), data.read(9093))


if __name__ == "__main__":
    data.io.save(data.file(9094, "policy"), *report())
