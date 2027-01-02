"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_mistcoastowl as base

SEEDS = range(183401001, 183401005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
