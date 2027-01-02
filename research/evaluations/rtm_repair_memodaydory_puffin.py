"""PUFFIN. Two literal layer-two writes for the learned six-coordinate model."""

import json
import sys
from pathlib import Path

import rtm_repair_memodaydory_finch as finch
import rtm_repair_memodaydory_osprey as osprey
import rtm_repair_memodaydory_raven as raven
import torch

SEEDS = (1755201, 1755202, 1755203)
TOL = 1e-9
TIE = 1e-12
MODES = ("memory", "compressed", "round7", "round31", "independent", "off")


def first_max(values):
    best = max(values)
    return next(i for i, v in enumerate(values) if best - v <= TIE)


def policy(rows):
    """Each branch has joint mass, already scaled by the stop total."""
    gains = [max(rows[i]) + max(rows[i + 1]) for i in (1, 3, 5)]
    action = first_max([max(rows[0]), *(g - 1 / 64 for g in gains)])
    return [action, first_max(gains) + 1, *(first_max(row) for row in rows)]


def rounded(state, scale):
    def quantize(v):
        return min(scale - 1, max(1 - scale, round(scale * v))) / scale

    return [*(quantize(v) for v in state[:5]), state[5]]


def store(stack, first, later):
    """The initial triple reaches token five only through the saved query and matrices."""
    n = len(first)
    initial = osprey.initial(stack, n)
    write = torch.cat((first, torch.zeros_like(first)), 1)
    _, state = osprey.step(stack, initial, 2, torch.full((n,), 4), write)
    recovered = osprey.recover(state)
    next_write = torch.cat((recovered[:, :3], later), 1)
    _, state = osprey.step(stack, state, 2, torch.full((n,), 5), next_write)
    final = osprey.recover(state)
    error = max(
        float((recovered - write).abs().max()),
        float((final - torch.cat((first, later), 1)).abs().max()),
    )
    if not error <= TOL:
        raise ArithmeticError("inaccurate memory recovery")
    return final.tolist(), error


def clean_mass(rows):
    return [[0.0 if abs(v) <= TIE else float(v) for v in row] for row in rows]


@torch.no_grad()
def compile_one(stack, fit, q):
    first, later = [], []
    for h in finch.HISTORIES:
        abc = raven.encode(fit, q, (*h[:3], 1, 1, 0))[:3]
        sul = raven.encode(fit, q, (1, 1, 1, *h[3:]))[3:]
        first.append(list(map(float, abc)))
        later.append(list(map(float, sul)))
    recovered, read_error = store(
        stack,
        torch.tensor(first, dtype=osprey.DT),
        torch.tensor(later, dtype=osprey.DT),
    )
    policies = {key: [] for key in MODES}
    score_error = 0.0
    for h, state in zip(finch.HISTORIES, recovered, strict=True):
        state[5] = 1 if state[5] > 0 else -1
        # No h, q or model hidden vector is given to any internal decoder.
        memory = raven.masses(fit, state)
        direct = raven.masses(fit, raven.encode(fit, q, h))
        for row, ref in zip(memory, direct, strict=True):
            for value, target in zip(row, ref, strict=True):
                gap = abs(value - float(target))
                if not gap <= TOL:
                    raise ArithmeticError("probabilities disagree")
                score_error = max(score_error, gap)
        for key, rows in (
            ("memory", memory),
            ("compressed", direct),
            ("round7", raven.masses(fit, rounded(state, 7))),
            ("round31", raven.masses(fit, rounded(state, 31))),
            ("independent", raven.masses(fit, [*state[:5], -1])),
            ("off", [[0.25] * 4] + [[0.125] * 4] * 6),
        ):
            masses = clean_mass(rows)
            if (
                key not in ("independent", "off")
                and state[5] == 1
                and sum(sum(masses[j]) == 0 for j in (1, 2)) != 1
            ):
                raise ArithmeticError("copy must have one possible response")
            policies[key].append(policy(masses))
    different = sum(
        a != b for a, b in zip(policies["memory"], policies["compressed"], strict=True)
    )
    return policies, {
        "read_error": read_error,
        "score_error": score_error,
        "policy_diff": different,
    }


def audit(device, seed):
    stack = osprey.ash.t.make(seed)
    return {
        "device": device["seed"],
        "seed": seed,
        "audit": {str(q): compile_one(stack, device["fit"], q)[1] for q in finch.TRAIN},
    }


if __name__ == "__main__":
    osprey.ash.t.setup()
    data = json.loads(Path(sys.argv[1]).read_text())
    print(
        json.dumps(
            [audit(d, s) for d, s in zip(data, SEEDS, strict=True)],
            sort_keys=True,
            indent=2,
            allow_nan=False,
        )
    )
