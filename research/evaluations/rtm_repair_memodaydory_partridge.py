"""PARTRIDGE. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_blackbird as model

SEEDS = range(30801001, 30801009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
