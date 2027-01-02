"""Run disjoint triple probes and (only after a commitment) two-feature tests."""

import json
import sys
from functools import lru_cache
from itertools import combinations
from pathlib import Path

import numpy as np
import rtm_regex_alert as io
import rtm_repair_memodaydory_triple_csv as tool
from rtm_repair_memodaydory_triple_plan import METHODS, Plan

REG = "8688a8842c0bf3373fecfa0382a4ae1699fb55e5"
FAULTS = tuple(
    sum(1 << i for i in combo)
    for size in range(4)
    for combo in combinations(range(10), size)
)
TESTS = tuple(sum(1 << i for i in combo) for combo in combinations(range(5), 3))
REQUESTS = ((3, 12), (5, 18), (9, 20), (17, 10), (6, 24))
HYPOTHESES = FAULTS[:11]
BUDGETS = tuple(range(5))


def contract(stage, parent):
    return {
        "registration": REG,
        "stage": stage,
        "choices": parent,
        "faults": list(FAULTS),
        "hypotheses": list(HYPOTHESES),
        "methods": list(METHODS),
        "tests": list(TESTS),
        "requests": [list(pair) for pair in REQUESTS],
        "budgets": list(BUDGETS),
    }


def possible(fault, required):
    # A hypothesis, not a call to the parser.
    return int(not fault or (required & fault) != fault)


def assumptions():
    faults = [0, *[(1 << i) | (1 << j) for i, j in combinations(range(5), 2)]]
    p = [[possible(f, t) for t in TESTS] for f in faults]
    y = [[possible(f, i) ^ possible(f, j) for i, j in REQUESTS] for f in faults]
    return np.asarray(p, dtype=np.int8), np.asarray(y, dtype=np.int8)


def environment(state):
    @lru_cache(maxsize=len(TESTS))
    def reply(i):
        required = TESTS[i]
        if required.bit_count() != 3:
            raise ValueError("Not an eligible query")
        return tool.trial(state, required)

    return reply


def choices():
    plan = Plan(*assumptions())
    shape = len(FAULTS), len(METHODS), len(BUDGETS)
    log = np.full((*shape, 4, 2), -1, dtype=np.int8)
    sets = np.empty(shape, dtype=np.int16)
    bits = np.empty((*shape, 5), dtype=np.int8)
    calls = np.empty(len(FAULTS), dtype=np.int8)
    for r, state in enumerate(FAULTS):
        reply = environment(state)
        for j, method in enumerate(METHODS):
            for limit in BUDGETS:
                trace, mask, votes = plan.diagnose(method, limit, reply)
                idx = r, j, limit
                if trace:
                    log[idx][: len(trace)] = trace
                sets[idx] = mask
                bits[idx] = votes
        calls[r] = reply.cache_info().misses
    return {"trace": log, "mask": sets, "bits": bits, "unique": calls}


def outcomes():
    tests = np.asarray(
        [[tool.trial(s, t) for t in TESTS] for s in FAULTS], dtype=np.int8
    )
    pairs = np.asarray(
        [[[tool.trial(s, u), tool.trial(s, v)] for u, v in REQUESTS] for s in FAULTS],
        dtype=np.int8,
    )
    single = np.asarray(
        [[tool.trial(s, 1 << k) for k in range(5)] for s in FAULTS], dtype=np.int8
    )
    return {"tests": tests, "pairs": pairs, "single": single}


def load(folder, stage, seal, parent=None):
    path = folder / (stage + ".json")
    raw = io.load(path, seal)
    if json.loads(path.read_text()) != {
        **contract(stage, parent),
        "raw": io.sha(path.with_suffix(".npz")),
    }:
        raise ValueError("Protocol mismatch")
    return raw


def collect(folder, parent=None):
    if not parent:
        folder.mkdir()
        io.save(folder / "choices.json", contract("choices", None), choices())
    else:
        load(folder, "choices", parent)
        io.save(folder / "outcomes.json", contract("outcomes", parent), outcomes())


if __name__ == "__main__":
    collect(Path(sys.argv[1]), *sys.argv[2:])
