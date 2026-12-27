"""HUMMINGBIRD. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_honeyguide as model

SEEDS = range(29201001, 29201009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
