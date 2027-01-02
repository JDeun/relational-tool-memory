"""BOOBOOK. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_ovenbird as model

SEEDS = range(29401001, 29401009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
