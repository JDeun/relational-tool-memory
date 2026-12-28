"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_mossroller as base

SEEDS = range(134201001, 134201004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
