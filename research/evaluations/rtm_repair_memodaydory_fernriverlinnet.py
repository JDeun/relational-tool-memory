"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_mistmeadowdove as base

SEEDS = range(151801001, 151801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
