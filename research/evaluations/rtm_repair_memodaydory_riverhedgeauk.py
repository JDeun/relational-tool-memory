"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_clearpinepipit as base

SEEDS = range(195001001, 195001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
