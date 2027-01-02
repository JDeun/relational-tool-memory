"""SYLPH. Stronger interference with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_sungem as model

SEEDS = range(26401001, 26401009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS, 1.6), sort_keys=True, separators=(",", ":")))
