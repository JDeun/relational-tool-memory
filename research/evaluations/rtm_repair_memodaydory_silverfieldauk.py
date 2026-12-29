"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_searidgefinch as base

SEEDS = range(172201001, 172201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
