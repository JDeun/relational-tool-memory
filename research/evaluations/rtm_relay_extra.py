"""Seal the supplemental single-pass comparison separately from the new trials."""

import json
import sys

import numpy as np
import torch
from rtm_relay_act import digest
from rtm_relay_shift import fresh, fresh_seed, sample_training_checks
from rtm_relay_update import VARIANTS, decisions, train
from rtm_relay_world import Probe, population


def run(nets, world, evidence, methods):
    states = {}
    traces = {}
    for mode in methods:
        tools = [[Probe(row) for row in world.truth] for _ in range(2)]
        answer, fp = decisions(
            nets, mode, evidence, lambda k, i, a, bank=tools: bank[k][i](a)
        )
        for k, group in enumerate(tools):
            assert np.array_equal(
                [probe.used for probe in group], answer[:, 4 * k] >= 0
            )
        traces[mode] = answer
        states[mode] = fp
    return traces, states


def trial(rep, extra):
    generate = population if extra else fresh
    train_data = generate(rep, True)
    probes = None if extra else sample_training_checks(train_data, rep)
    nets, fit = train(rep, train_data.evidence, train_data.answers(), probes)
    world = generate(rep, False)
    methods = ("once",) if extra else VARIANTS
    logs = []
    control = []
    for corrupt in (True, False, True, False):
        rows, state = run(nets, world, world.ledger(corrupt), methods)
        logs.append(
            {"states": state, "actions": {k: digest(v) for k, v in rows.items()}}
        )
        if len(control) < 2:
            control.append(rows)
    other = world.ledger(False)
    other.audit[::2] = world.ledger(True).audit[::2]
    mixed, _ = run(nets, world, other, methods)
    return {
        "fit": fit,
        "probes": None if extra else [v.tolist() for v in probes],
        "restoration": logs,
        "locality": {m: [digest(v[::2]), digest(v[1::2])] for m, v in mixed.items()},
        "truth": world.truth.tolist(),
        "task": world.task.tolist(),
        "damage": world.damage.tolist(),
        "evidence": {k: v.tolist() for k, v in vars(world.evidence).items()},
        "records": [{k: v.tolist() for k, v in rec.items()} for rec in control],
    }


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    rep = int(sys.argv[1])
    print(
        json.dumps(
            {
                "rep": rep,
                "seeds": [fresh_seed(rep, i) for i in range(5)],
                "supplement": trial(rep, True),
                "fresh": trial(rep, False),
            },
            allow_nan=False,
            sort_keys=True,
            separators=(",", ":"),
        )
    )
