"""COCKATIEL. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_spinifex as model

SEEDS = range(31401001, 31401009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
