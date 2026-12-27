"""COCKATOO. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_manakin as model

SEEDS = range(29601001, 29601009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
