"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_stonecragjay as base

SEEDS = range(262401001, 262401005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
