"""TRUNNION. Fit new historical models and plan across both sensor polarities."""

import json

import rtm_repair_memodaydory_foresheet as f
import rtm_repair_memodaydory_galleon as g
import torch

SEEDS = range(1601201, 1601205)
LEVELS = (0, 1, 4, 7, 8)


def plan(weights, kind, h, channels="ZE"):
    """Mix at the root over joint response and observation paths, not per event."""
    if not 0 <= h <= 1 or channels not in ("", "Z", "E", "ZE"):
        raise ValueError
    law = (1 - h) * f._forecast(weights, kind) + h * f._forecast(weights, kind, True)
    mass = law.sum(-1)
    reward = (mass[:, :, None] + 3 * law - law.flip(-1)) / 4 if kind == "joint" else law
    answers = f._best(reward / mass[:, :, None])
    stop = f._select(reward, answers)
    actions = torch.zeros((len(weights), 5), dtype=torch.long)
    value = stop[:, 5:]
    for start, end in ((1, 5), (0, 1)):
        p = mass[:, start:end, None]
        next_value = value.reshape(len(weights), end - start, 2, 2).sum(-1) - f.COST * p
        for j, key in enumerate("ZE"):
            if key not in channels:
                next_value[:, :, j] = -torch.inf
        values = torch.cat([stop[:, start:end, None], next_value], 2)
        selection = f._best(values / p)
        actions[:, start:end] = selection
        value = f._select(values, selection)
    return f.Policy(answers, actions)


def expect(policy, truth, kind, h):
    return (1 - h) * f.expect(policy, truth, kind) + h * f.expect(
        policy, truth, kind, True
    )


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps({i: g.train(i) for i in SEEDS}, sort_keys=True, allow_nan=False))
