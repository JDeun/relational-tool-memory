"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_firriverfinch as base

SEEDS = range(345001001, 345001009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
