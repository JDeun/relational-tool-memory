"""R9072. Spend the same number of single-bit provenance queries on grouped uses."""

import sqlite3
from contextlib import closing

import numpy as np
import rtm_repair_memodayanchorvote_data as anchor
import rtm_repair_memodayproofbudget_data as data
from rtm_repair_memodayproofbudget_fit import risk


def priorities(groups, features, risks, ties, method):
    if method not in range(4):
        raise ValueError("Expected one of four inspection orders")
    jobs = []
    for i, candidate, cols in groups:
        value = (risks[i, cols].sum(), (1 - features[i, cols, 0]).sum(), len(cols), 0)[
            method
        ]
        jobs.append((-value, -ties[i, candidate], i, candidate))
    return [(i, j) for _, _, i, j in sorted(jobs)[:16]]


def check_links(ids, features, risks, tie):
    # Membership is held by the database. Request and candidate tokens belong to
    # different namespaces; the ordering functions do not receive the registry.
    rng = np.random.default_rng(907002)
    requests = [f"Q{i}" for i in rng.permutation(64)]
    cases = [f"C{i}" for i in rng.permutation(128)]
    queries = np.full((4, 5, 16, 3), -1, dtype=np.int64)
    blocked = np.zeros((4, 5, 64, 4), bool)
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute(
            "CREATE TABLE origin (request TEXT PRIMARY KEY, source TEXT NOT NULL)"
        )
        db.executemany(
            "INSERT INTO origin VALUES (?, ?)", zip(requests, cases[:64], strict=True)
        )
        db.commit()
        db.execute("PRAGMA query_only=ON")
        sql = "SELECT EXISTS(SELECT 1 FROM origin WHERE request = ? AND source = ?)"
        for p in range(4):
            groups = [
                (i, int(c), np.flatnonzero(row == c))
                for i, row in enumerate(ids[p])
                for c in np.unique(row)
                if c >= 0
            ]
            for method in range(4):
                order = priorities(groups, features[p], risks[p], tie[p], method)
                for k, (i, c) in enumerate(order):
                    (bit,) = db.execute(sql, (requests[i], cases[c])).fetchone()
                    queries[p, method, k] = [i, c, bit]
                    if not bit:
                        blocked[p, method, i] |= ids[p, i] == c
    return queries, blocked


def run(obs, plan, raw, pol, model):
    ids, x = data.features(
        obs, raw, anchor.prev.read(9055), anchor.prev.read(9057), plan
    )
    np.testing.assert_array_equal(ids, raw["chosen"][:, 0])
    u = risk(model, ids, x)
    tie = np.random.default_rng(907001).random((3, 64, 128))[[0, 1, 2, 0]]
    queries, blocked = check_links(ids, x, u, tie)
    score = pol["scores"][:, :4]
    # A failed link uses the observed erasure; no alternative identity is revealed.
    adjusted = np.where(blocked[:, :, None], score[:, None, :1], score[:, None])
    for v in (blocked, queries, adjusted):
        np.testing.assert_array_equal(v[0], v[-1])
    return {
        "ids": ids,
        "features": x,
        "risk": u,
        "tie": tie,
        "queries": queries,
        "blocked": blocked,
        "pred": (adjusted > 0).astype(np.int64),
        "scores": adjusted,
    }


def report():
    sources = (9055, 9057, 9064, 9065, 9066, 9067, 9071)
    return {
        "run": 9072,
        "registration": data.REG,
        "sources": [data.PINS[n] for n in sources],
        "seed": 907001,
        "policies": data.METHODS,
        "layout": "Phase, check policy, arm. SQL trace has request, selected candidate, returned membership bit. Missing checks padded with -1. Underlying Qwen predictions replayed.",
    }, run(*(anchor.read(n) for n in range(9064, 9068)), data.read(9071))


if __name__ == "__main__":
    data.io.save(data.file(9072, "policy"), *report())
