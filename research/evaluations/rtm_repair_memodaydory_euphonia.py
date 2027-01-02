"""EUPHONIA. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_hawfinch as model

SEEDS = range(30401001, 30401009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
