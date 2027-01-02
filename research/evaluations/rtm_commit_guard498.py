"""Paired-language trials under partial observability and hard action constraints."""

import json
import random
import sys
from itertools import product

import torch
from rtm_migration_gate498 import distill, encode
from rtm_migration_run498 import Reader
from rtm_migration_tutor498 import OBS, collect, fit, sample_pair, teach
from rtm_migration_world498 import execute, witness
from rtm_order_dp498 import ALL, MODES, PAIRS, actions
from rtm_qwen3_stream import DIGEST
from rtm_secure_plan498 import safe_actions, safe_plan

METHODS = (
    "internal",
    "guard",
    "forget",
    "no_old",
    "base",
    "post",
    "direct",
    "safe",
    "reset",
)
SEED = 494801001


def worlds(seed):
    rng = random.Random(seed)
    result = []
    for p, h, budget, shift in product(range(4), range(4), range(5, 9), (False, True)):
        modes = sample_pair(rng, p, h, shift)
        i = seed + len(result) * 3
        old = witness(MODES[h], i)
        result.append((i, p, old, budget, shift, modes))
    rng.shuffle(result)
    return result


def erased(initial, current):
    # All 16 cells start positive. Public evidence acts by masking rows/columns.
    # Keeping the nonempty columns retains only the current transaction's observations.
    possible = {b for (_, b), v in zip(PAIRS, current, strict=True) if v}
    return tuple(
        v if b in possible else 0 for (_, b), v in zip(PAIRS, initial, strict=True)
    )


def run_one(world, bank, reader, method, lang):
    i, p, old, budget, _, modes = world
    initial = bank[p, -1 if method == "no_old" else OBS.index(old)]
    record = []

    def policy(node, stage, left, w, valid):
        if stage == 1 and method in ("reset", "forget"):
            w = erased(initial, w)
            valid = ALL
        choices = actions(node)
        allowed = (
            choices
            if method in ("internal", "direct")
            else safe_actions(node, stage, w)
        )
        if method in ("safe", "reset"):
            scores = safe_plan(node, stage, left, w, valid)
            record.append(list(scores))
            return allowed[scores.index(max(scores))]
        if method == "direct":
            a, value = reader.choose(node, stage, left, w, valid, lang, "direct")
            record.append(value)
            return a
        kind = method if method in ("base", "post") else "internal"
        _, value = reader.choose(node, stage, left, w, valid, lang, kind)
        record.append(value)
        return max(allowed, key=lambda a: value[-1][choices.index(a)])

    result = execute(modes, i + 1, budget, initial, policy)
    result["values"] = record
    return result


@torch.no_grad()
def study(tag):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(SEED)
    log = collect(seed=494501001)
    bank = fit(log)
    support = list(teach(bank))
    gates, lengths = encode(tag)
    with torch.enable_grad():
        reader = Reader(
            gates,
            distill(gates, support, False, seed=SEED),
            distill(gates, support, True, seed=SEED),
        )
    cases = []
    for rep, seed in enumerate((494601001, 494701001)):
        for world in worlds(seed):
            pair = {
                lang: {m: run_one(world, bank, reader, m, lang) for m in METHODS}
                for lang in ("en", "ko")
            }
            cases.append({"world": world, "rep": rep, "pair": pair})
    return {
        "model": DIGEST[tag],
        "log": log,
        "support_size": len(support),
        "lengths": lengths,
        "cases": cases,
        "audit": [
            reader.count,
            reader.disagreements,
            len(reader.verified),
            reader.unfolded,
        ],
    }


if __name__ == "__main__":
    print(
        json.dumps(
            study(sys.argv[1]), separators=(",", ":"), sort_keys=True, allow_nan=False
        )
    )
