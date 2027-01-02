"""Generate blind traces in a fixed order. This file never gets evaluation answers."""

import hashlib
import json
import sys

import numpy as np
import torch
from rtm_induce_net import fit
from rtm_induce_search import MODES, solve
from rtm_induce_tasks import SEEDS, cases


def freeze(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False)


def digest(obj):
    return hashlib.sha256(freeze(obj).encode()).hexdigest()


def dispatch(models, rows, history, new_tool):
    decision = {}
    for mode in MODES:
        source = {"matched": "memory", "fixed": "solo"}.get(mode)
        probe = decision[source]["check"][0] if source else None
        decision[mode] = solve(models, rows, history, new_tool(), mode, probe)
    assert decision["memory"] == decision["external"]
    assert decision["direct"]["attempts"] == decision["late"]["attempts"]
    assert decision["direct"]["check"] == decision["late"]["check"]
    if decision["memory"]["check"] == decision["solo"]["check"]:
        assert decision["memory"] == decision["fixed"]
        assert decision["solo"] == decision["matched"]
    return decision


def rollout(models, worlds):
    out = [{"events": [], "replay": []} for _ in worlds]
    for turn in range(4):
        order = range(len(worlds)) if turn < 2 else reversed(range(len(worlds)))
        for i in order:
            w = worlds[i]
            records = w.dirty if turn % 2 == 0 else w.clean
            if turn < 2:
                decisions = dispatch(models, w.rows, records, w.oracle)
                out[i]["events"].append(decisions)
                result = decisions["memory"]
            else:
                result = solve(models, w.rows, records, w.oracle(), "memory")
            out[i]["replay"].append(digest(result))
    for item in out:
        assert item["replay"] == item["replay"][:2] * 2
    return out


def run(rep):
    seed = SEEDS[rep]
    models, train = fit(seed)
    logs = rollout(models, cases(rep))
    return {
        "seed": seed,
        "train": train,
        "runs": logs,
        "versions": [str(torch.__version__), str(np.__version__)],
    }


if __name__ == "__main__":
    print(freeze(run(int(sys.argv[1]))))
