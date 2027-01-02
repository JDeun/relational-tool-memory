"""Train three relation readers with the same labels. Lock pre-probe decisions."""

import hashlib
import json
import sys

import numpy as np
import route_bayes as bayes
import route_memory as memory
import torch
from route_lab import SEEDS, make
from route_policy import choose, condition, plan
from route_replica import replica

CONFIG = {
    "inside": ("inside", "inside", "adaptive"),
    "one": ("inside", "inside", "one"),
    "two": ("inside", "inside", "two"),
    "three": ("inside", "inside", "three"),
    "entropy": ("inside", "inside", "entropy"),
    "random": ("inside", "inside", "random"),
    "off": ("inside", "off", "adaptive"),
    "reverse": ("inside", "reverse", "adaptive"),
    "late": ("inside", "late", "adaptive"),
    "after": ("late", "late", "adaptive"),
    "no_read": ("off", "off", "adaptive"),
}
REFERENCE = [[0.5, 0.03, 0.5], [0.5, 0.32, 0.5]]


def training(seed):
    env = make(seed, train=True)
    data = env.public()
    result = {
        name: bayes.fit(*data[:2], env.current, mixed).tolist()
        for name, mixed in (("single", False), ("mixture", True))
    }
    result["target_prior"] = REFERENCE
    modules = {}
    for mode in ("inside", "late", "off"):
        net, record = memory.train(seed + 1, data, env.current, mode)
        modules[mode] = net
        result[mode] = record
    return result, modules


def infer(name, data, record, modules, random_rank=None, measure=True):
    if name == "external":
        p, d, r = replica(*data, record["inside"]["weights"])
        return p, d, r, []
    if name in CONFIG:
        key, mode, rule = CONFIG[name]
        model = modules[key]
        if measure:
            return memory.trace(model, data, mode, rule, random_rank)
        return (*model.run(data, mode, rule, random_rank), [])
    p = bayes.posterior(*data[:2], record[name])
    return p, np.zeros(len(p), int), np.zeros(len(p)), []


def digest(p):
    return hashlib.sha256(np.ascontiguousarray(p, dtype="<f8").tobytes()).hexdigest()


def apply_answer(name, p, probes, a, y):
    if name in CONFIG:
        return memory.correct(p, probes, a, y)
    return condition(p, probes, a, y)


def finish(name, env, data, p, a):
    _, _, tasks, probes, _ = data
    y = env.probe(a)
    posterior = apply_answer(name, p, probes, a, y)
    pair = choose(posterior, tasks)
    return {
        "a": a.tolist(),
        "y": y.tolist(),
        "pair": pair.tolist(),
        "updated": digest(posterior),
    }


def primary(name, env, record, models, order):
    data = env.public()
    p, d, r, sizes = infer(name, data, record, models, order)
    a, counts = plan(p, *data[2:], return_counts=True)
    own = finish(name, env, data, p, a)
    return {
        "p": p.tolist(),
        "depth": d.tolist(),
        "rank": r.tolist(),
        "block": sizes,
        "enumerated": counts.tolist(),
        "own": own,
    }


def replay(name, env, record, models, order, base):
    rows = np.arange(0, len(env.current), 64)
    altered = env.edit(rows)
    restored = altered.edit(rows)
    reapplied = restored.edit(rows)
    change = primary(name, altered, record, models, order)
    undo = primary(name, restored, record, models, order)
    again = primary(name, reapplied, record, models, order)
    assert base == undo and change == again
    return {
        "changed": change,
        "before": digest(base["p"]),
        "restored": digest(undo["p"]),
        "reapplied": digest(again["p"]),
    }


def run(seed):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    record, models = training(seed)
    env = make(seed + 2)
    data = env.public()
    order = np.random.default_rng(seed + 3).permutation(len(env.current))
    result = {}
    for name in (*CONFIG, "external", "single", "mixture", "target_prior"):
        result[name] = primary(name, env, record, models, order)
    for name, item in result.items():
        p = np.array(item["p"])
        item["never"] = finish(name, env, data, p, np.full(len(p), -1, dtype=int))
        item["fixed"] = finish(name, env, data, p, np.zeros(len(p), dtype=int))
        for reference in ("mixture", "inside"):
            item[reference] = finish(
                name, env, data, p, np.array(result[reference]["own"]["a"])
            )
    for name in ("inside", "external", "two", "no_read", "mixture", "single"):
        base = {
            k: result[name][k]
            for k in ("p", "depth", "rank", "block", "enumerated", "own")
        }
        result[name]["audit"] = replay(name, env, record, models, order, base)
    return {
        "seed": seed,
        "training": record,
        "env": env.dump(),
        "random": order.tolist(),
        "answers": env.deliver().tolist(),
        "models": result,
    }


if __name__ == "__main__":
    print(
        json.dumps(
            run(SEEDS[sys.argv[1]]),
            allow_nan=False,
            separators=(",", ":"),
            sort_keys=True,
        )
    )
