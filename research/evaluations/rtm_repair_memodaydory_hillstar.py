"""HILLSTAR. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_snowcap as model

SEEDS = range(26201001, 26201009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
