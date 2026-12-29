"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_juniperbanktern as base

SEEDS = range(168201001, 168201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
