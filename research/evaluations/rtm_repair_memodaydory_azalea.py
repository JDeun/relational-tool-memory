"""AZALEA. New network and input draws for the source-hypothesis comparison."""

import json

import rtm_repair_memodaydory_dahlia as d
import torch

SEEDS = tuple(range(1792301, 1792305))
BATCH = d.BATCH
DT = d.DT
setup = d.setup


@torch.no_grad()
def _batch(seed):
    if seed not in SEEDS:
        raise ValueError("unregistered AZALEA network seed")
    stack = d.a.t.make(seed)
    words = stack.ctx.net.w["model.embed_tokens.weight"]
    raw = d.inputs(seed + 100, BATCH, len(words))
    prefix, left, right, alpha = raw
    caches = d.a.initial(stack, BATCH)
    for ids in prefix.T:
        _, _, caches = d.advance(stack, caches, words[ids])
    mixed = d.mix(words, left, right, alpha)
    taps, last_hidden, caches = d.advance(stack, caches, mixed)
    features = d.direction(taps[0][2])
    return (stack, features, taps, last_hidden, caches), raw


def prepare(seed):
    return _batch(seed)[0]


def evaluate():
    records, contexts = [], []
    for seed in SEEDS:
        result, raw = _batch(seed)
        contexts.extend(result[1].tolist())
        for prefix, left, right, alpha in zip(*(v.tolist() for v in raw), strict=True):
            records.append(
                {
                    "seed": seed,
                    "input_seed": seed + 100,
                    "prefix": prefix,
                    "left": left,
                    "right": right,
                    "alpha": alpha,
                }
            )
    return {
        "inputs": records,
        "contexts": contexts,
        "mix": "alpha * left + (1 - alpha) * right",
    }


if __name__ == "__main__":
    setup()
    print(
        json.dumps(evaluate(), allow_nan=False, sort_keys=True, separators=(",", ":"))
    )
