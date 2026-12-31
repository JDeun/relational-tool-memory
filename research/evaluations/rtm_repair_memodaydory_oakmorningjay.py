"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_dawnshorewren as base

SEEDS = range(269001001, 269001013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
