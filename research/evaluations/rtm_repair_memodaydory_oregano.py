"""OREGANO. Replace five matrix entries, then measure the cost on ordinary tokens."""

import json
import sys
from collections import Counter
from fractions import Fraction
from pathlib import Path

import rtm_repair_memodaydory_ash as a
import rtm_repair_memodaydory_paprika as p
import torch

SITES = (0, 2, 4)
TOL = 1e-9


def store(state, values):
    # Flattening the strided rows can produce a copy. Assign into the matrix itself.
    v = torch.tensor(values, dtype=a.DT)
    state[:, :2, 0, :] = v[:, :4].reshape(-1, 2, 2)
    state[:, 2, 0, 0] = v[:, 4]


def read(state):
    return state[:, :3, 0, :].flatten(1)[:, :5].tolist()


def step(stack, caches, token, site=None, writer=None):
    words = stack.ctx.net.w["model.embed_tokens.weight"]
    x = words[torch.full((len(caches[0].state),), token, dtype=torch.long)]
    saved = []
    count = Counter()
    for layer, net, previous in zip(SITES, stack.nets, caches, strict=True):
        current, u, r = a.g.project(net, previous, x, count)
        if layer == site:
            store(current.state, writer(previous.state))
        x = a.g.emit(net, layer, x, u, r, current.state, count)
        saved.append(current)
    return x, tuple(saved)


def distance(left, right):
    return float((left - right).abs().max())


def scores(data, states):
    rows = []
    for state in states:
        m = p.masses(data, state)
        gains = [max(m[j]) + max(m[j + 1]) - 1 / 64 for j in range(1, 13, 2)]
        rows.append([*gains, *(v for branch in m for v in branch)])
    return torch.tensor(rows, dtype=a.DT)


def diagnose(data, q, matrix, token):
    """Recompute direct values for comparison only. Return no reference state."""
    expected = [p.initial(data, h) for h in p.HIST]
    if token == 5:
        expected = [
            p.update(data, q, h, row) for h, row in zip(p.HIST, expected, strict=True)
        ]
    actual = read(matrix)
    error = distance(
        torch.tensor(actual, dtype=a.DT), torch.tensor(expected, dtype=a.DT)
    )
    if token == 4:
        return error
    return error, distance(scores(data, actual), scores(data, expected))


def physical(stack, site, data, q):
    """The recurrent caches alone pass the written evidence to the next token."""

    def first(_):
        return [p.initial(data, h) for h in p.HIST]

    def second(previous):
        return [
            p.update(data, q, h, old)
            for h, old in zip(p.HIST, read(previous), strict=True)
        ]

    index = SITES.index(site)
    caches = a.initial(stack, len(p.HIST))
    _, caches = step(stack, caches, 4, site, first)
    error4 = diagnose(data, q, caches[index].state, 4)
    _, caches = step(stack, caches, 5, site, second)
    error5, score_error = diagnose(data, q, caches[index].state, 5)
    decisions = [p.policy(data, row) for row in read(caches[index].state)]
    six, caches = step(stack, caches, 6)
    seven, _ = step(stack, caches, 7)
    return decisions, (six, seven), (error4, error5, score_error)


def ordinary(stack):
    """Start from the prefix before token 4, with no intervention."""
    caches = a.initial(stack, len(p.HIST))
    trace = []
    for token in (4, 5, 6, 7):
        x, caches = step(stack, caches, token)
        trace.append((x, caches))
    return trace


def compare(clean, replay, suffix):
    state_error = output_error = 0.0
    for (x, before), (y, after) in zip(clean, replay, strict=True):
        output_error = max(output_error, distance(x, y))
        state_error = max(state_error, a.g.cache_error(before, after))
    effects = {}
    for token, actual in zip((6, 7), suffix, strict=True):
        diff = (actual - clean[token - 4][0]).abs().amax(1)
        effects[str(token)] = {
            "changed": int((diff > TOL).sum()),
            "max_abs": float(diff.max()),
        }
    return state_error, output_error, effects


@torch.no_grad()
def verify(data, frozen):
    seed = 1765201 + (data["seed"] - 1765101)
    stack = a.t.make(seed)
    clean = ordinary(stack)
    q = Fraction(frozen["q"])
    policies = dict(frozen["policies"])
    checks = {}
    for site in SITES:
        name = f"layer{site}"
        rows, suffix, errors = physical(stack, site, data, q)
        different = sum(x != y for x, y in zip(rows, policies["pooled"], strict=True))
        state, output, effects = compare(clean, ordinary(stack), suffix)
        if different or not all(e <= TOL for e in (*errors, state, output)):
            raise ArithmeticError(f"inconsistent write or replay at {name}")
        policies[name] = rows
        checks[name] = {
            "initial_error": errors[0],
            "update_error": errors[1],
            "score_error": errors[2],
            "different": different,
            "undo_state": state,
            "undo_output": output,
            "suffix": effects,
        }
    return {**frozen, "network_seed": seed, "policies": policies, "checks": checks}


if __name__ == "__main__":
    a.t.setup()
    fits = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    tables = json.loads(Path(sys.argv[2]).read_text(encoding="utf-8"))
    by_device = {(d["seed"], d["repeats"]): d for d in fits}
    results = [verify(by_device[t["device"], t["repeats"]], t) for t in tables]
    print(json.dumps(results, sort_keys=True, allow_nan=False))
