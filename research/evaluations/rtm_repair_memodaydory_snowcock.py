"""SNOWCOCK. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_weaverbird as model

SEEDS = range(31201001, 31201009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
