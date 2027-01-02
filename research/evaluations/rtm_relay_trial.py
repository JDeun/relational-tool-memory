"""Train, then seal decision traces. Scoring is in a separate executable."""

import json
import platform
import sys

import numpy as np
import torch
from rtm_relay_act import digest, infer, rollout
from rtm_relay_fit import fit
from rtm_relay_protocol import MODES, seed
from rtm_relay_world import Probe, population


def evaluate(nets, world, events):
    outcomes = {}
    fingerprints = {}
    keep = {}
    for mode in MODES:
        memory = None
        writes = []
        if mode == "blend":
            dist = keep["direct"]
            partner = keep["flat"]
        else:
            dist, state, memory = infer(nets, events, mode)
            partner = None
            fingerprints[mode] = digest(state)
            if mode in ("direct", "flat"):
                keep[mode] = dist
        columns = []
        for optional in (False, True):
            tools = [Probe(row) for row in world.truth]
            trace = rollout(
                dist,
                optional,
                lambda i, a, bank=tools: bank[i](a),
                partner,
                memory if mode not in ("direct", "vote") else None,
                writes,
            )
            assert np.array_equal([x.used for x in tools], trace[:, 0] >= 0)
            columns.append(trace)
        if writes:
            fingerprints[mode + ".response"] = writes
        outcomes[mode] = np.column_stack(columns)
    return outcomes, fingerprints


def experiment(rep):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    train = population(rep, True)
    nets, fitlog = fit(rep, train.evidence, train.answers())
    del train
    world = population(rep, False)
    entries = []
    controls = []
    for corrupt in (True, False, True, False):
        ledger = world.ledger(corrupt)
        actions, fp = evaluate(nets, world, ledger)
        entries.append(
            {"states": fp, "actions": {k: digest(v) for k, v in actions.items()}}
        )
        if len(controls) < 2:
            controls.append(actions)
    # Change half the rows. Unrelated episodes must be invariant in the same batch.
    mixed = world.ledger(False)
    mixed.audit[::2] = world.ledger(True).audit[::2]
    changed, _ = evaluate(nets, world, mixed)
    independent = {}
    for mode, out in changed.items():
        independent[mode] = [
            digest(out[::2]),
            digest(controls[0][mode][::2]),
            digest(out[1::2]),
            digest(controls[1][mode][1::2]),
        ]
    return {
        "rep": rep,
        "versions": [platform.python_version(), torch.__version__, np.__version__],
        "seeds": [seed(rep, k) for k in range(4)],
        "fit": fitlog,
        "restoration": entries,
        "locality": independent,
        "evidence": {k: v.tolist() for k, v in vars(world.evidence).items()},
        "truth": world.truth.tolist(),
        "task": world.task.tolist(),
        "damage": world.damage.tolist(),
        "records": [
            {k: v.tolist() for k, v in actions.items()} for actions in controls
        ],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            experiment(int(sys.argv[1])),
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    )
