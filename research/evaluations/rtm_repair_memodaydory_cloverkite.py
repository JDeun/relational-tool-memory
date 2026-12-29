"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_bronzerail as base

SEEDS = range(138601001, 138601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
