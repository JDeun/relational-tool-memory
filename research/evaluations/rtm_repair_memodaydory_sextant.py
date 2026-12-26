"""SEXTANT. Independent training for a four-bit, revision-aware codebook."""

import json

import rtm_repair_memodaydory_clinker as c
import torch

SEEDS = range(1582101, 1582105)


def train():
    if set(SEEDS) & set(c.SEEDS):
        raise ValueError("Disjoint initializations required")
    return {seed: c.trial(seed) for seed in SEEDS}


if __name__ == "__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    print(json.dumps(train(), sort_keys=True, allow_nan=False))
