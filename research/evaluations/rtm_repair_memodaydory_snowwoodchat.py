"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_amberfirthrail as base

SEEDS = range(261001001, 261001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
