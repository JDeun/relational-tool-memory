"""SILKTAIL. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_grasswren as model

SEEDS = range(28601001, 28601009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
