"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_glacierbrooklark as base

SEEDS = range(174601001, 174601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
