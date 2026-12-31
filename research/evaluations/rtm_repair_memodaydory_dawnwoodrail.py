"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_hazelmeadowpipit as base

SEEDS = range(263201001, 263201013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
