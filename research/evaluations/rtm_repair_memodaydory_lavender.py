"""LAVENDER. Independent continuous probes for the gate and normalization audit."""

import json

import rtm_repair_memodaydory_dahlia as d
import torch

SEEDS = tuple(range(1793201, 1793205))
BATCH = d.BATCH


def records(seed, words):
    return d.inputs(seed + 100, BATCH, len(words))


@torch.no_grad()
def prepare(seed):
    if seed not in SEEDS:
        raise ValueError("unregistered network")
    stack = d.a.t.make(seed)
    words = stack.ctx.net.w["model.embed_tokens.weight"]
    prefix, left, right, weight = records(seed, words)
    caches = d.a.initial(stack, BATCH)
    for ids in prefix.T:
        _, _, caches = d.advance(stack, caches, words[ids])
    taps, out, saved = d.advance(stack, caches, d.mix(words, left, right, weight))
    return stack, d.direction(taps[0][2]), taps, out, saved


def evaluate():
    data = []
    queries = []
    for seed in SEEDS:
        stack, f, _, _, _ = prepare(seed)
        queries.extend(f.tolist())
        data.append(
            [
                v.tolist()
                for v in records(seed, stack.ctx.net.w["model.embed_tokens.weight"])
            ]
        )
    return {
        "contexts": queries,
        "seeds": SEEDS,
        "inputs": data,
        "fields": ["prefix", "left", "right", "left_weight"],
    }


if __name__ == "__main__":
    d.setup()
    print(
        json.dumps(evaluate(), sort_keys=True, separators=(",", ":"), allow_nan=False)
    )
