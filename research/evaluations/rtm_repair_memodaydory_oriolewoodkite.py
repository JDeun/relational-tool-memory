"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_clearpeakchat as base

SEEDS = range(178201001, 178201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
