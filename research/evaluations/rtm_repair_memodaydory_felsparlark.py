"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_ambertriller as base

SEEDS = range(140801001, 140801004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
