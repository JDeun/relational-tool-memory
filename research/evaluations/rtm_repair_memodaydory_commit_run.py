"""Run three separate synthetic SQLite stages, keeping each original file."""

import json
import sqlite3
import sys
from itertools import product
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
from rtm_repair_memodaydory_commit_policy import ARMS, BUDGET, PRICES, execute, policies
from rtm_repair_memodaydory_commit_tool import probe, target

REG = "211c4a39ee68507cb58e5ed4215acd6714460e64"
SEED = 985501
PROFILES = tuple(product(range(3), range(2), range(2)))
N = len(PROFILES)
STAGES = ("memory", "choices", "outcomes")


def metadata(stage, parent):
    return {
        "registration": REG,
        "sqlite": sqlite3.sqlite_version,
        "seed": SEED,
        "stage": stage,
        "arms": list(ARMS),
        "prices": list(PRICES),
        "budget": BUDGET,
        "previous": parent,
    }


def labels(targets):
    return (targets[..., ::2] != targets[..., 1::2]).astype(np.int8)


def memory():
    probes = np.array(
        [[probe(p, j, 10000 + i) for j in range(5)] for i, p in enumerate(PROFILES)],
        dtype=np.int8,
    )
    targets = np.array(
        [[target(p, j, 10000 + i) for j in range(8)] for i, p in enumerate(PROFILES)],
        dtype=np.int8,
    )
    if len(np.unique(probes, axis=0)) != N:
        raise ValueError("Calibration lacks distinct signatures")
    y = labels(targets)
    records = []
    trees = []
    for old, p in enumerate(PROFILES):
        recent = list(range(N)) + [old] * 8
        for j, q in enumerate(PROFILES):
            if sum(a != b for a, b in zip(p, q, strict=True)) == 1:
                recent.extend((j, j))
        if len(recent) != 28:
            raise ArithmeticError("Incorrect history")
        records.append(recent)
        trees.append(policies(probes, y, np.bincount(recent, minlength=N), y[old]))
    return {
        "probes": probes,
        "targets": targets,
        "records": np.array(records, np.int8),
        "plans": np.array(json.dumps(trees, separators=(",", ":"))),
    }


def order():
    return np.random.default_rng(SEED).permutation(N * N)


def decisions(plans, old, observe):
    steps = np.full((len(ARMS), 3, 2), -1, dtype=np.int8)
    pred = np.empty((len(ARMS), 4), np.int8)
    cost = np.zeros(len(ARMS), np.int8)
    cache = {}

    def one(j):
        if j not in cache:
            cache[j] = observe(j)
        return cache[j]

    for arm, tree in enumerate(plans[old]):
        values, trace, units = execute(tree, one)
        pred[arm] = values
        for t, item in enumerate(trace):
            steps[arm, t] = item
        cost[arm] = units
    return steps, pred, cost


def choices(plans):
    all_rows = []
    for i, item in enumerate(order().tolist()):
        old, now = divmod(item, N)

        def observe(j, i=i, now=now):
            return probe(PROFILES[now], j, 20000 + i)

        all_rows.append(decisions(plans, old, observe))
    steps, pred, cost = (np.stack(rows, axis=1) for rows in zip(*all_rows, strict=True))
    return {"steps": steps, "pred": pred, "cost": cost}


def outcomes():
    result = np.array(
        [
            [target(PROFILES[slot % N], j, 30000 + i) for j in range(8)]
            for i, slot in enumerate(order().tolist())
        ],
        dtype=np.int8,
    )
    return {"targets": result}


def verify_chain(folder, seals):
    if len(seals) > 3:
        raise ValueError("Too many stages")
    parent = None
    for j, seal in enumerate(seals):
        meta = folder / (STAGES[j] + ".json")
        if io.sha(meta) != seal or json.loads(meta.read_text()) != {
            **metadata(STAGES[j], parent),
            "raw": io.sha(meta.with_suffix(".npz")),
        }:
            raise ValueError("Mismatched previous stage")
        parent = seal
    return parent


def collect(folder, stage, seals):
    if stage not in STAGES or len(seals) != STAGES.index(stage):
        raise ValueError("Need all preceding commitments, in order")
    if not seals:
        folder.mkdir()
    parent = verify_chain(folder, seals)
    path = folder / (stage + ".json")
    if path.exists() or path.with_suffix(".npz").exists():
        raise FileExistsError(path)
    if stage == "memory":
        data = memory()
    elif stage == "choices":
        with np.load(folder / "memory.npz", allow_pickle=False) as f:
            data = choices(json.loads(f["plans"].item()))
    else:
        data = outcomes()
    io.save(path, metadata(stage, parent), data)


if __name__ == "__main__":
    collect(Path(sys.argv[1]), sys.argv[2], sys.argv[3:])
