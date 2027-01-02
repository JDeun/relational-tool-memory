"""STARFRONTLET. Independent repetition with new devices, observations and parameters."""

import json

import rtm_repair_memodaydory_sunangel as model

SEEDS = range(26601001, 26601009)

if __name__ == "__main__":
    print(json.dumps(model.study(SEEDS), sort_keys=True, separators=(",", ":")))
