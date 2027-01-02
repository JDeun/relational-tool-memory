"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_hazeloriole as base

SEEDS = range(140001001, 140001004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
