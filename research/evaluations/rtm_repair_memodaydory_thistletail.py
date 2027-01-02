"""THISTLETAIL. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_mountaingem as model

SEEDS = range(28401001, 28401009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
