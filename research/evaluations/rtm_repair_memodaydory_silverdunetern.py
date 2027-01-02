"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_rainforestjay as base

SEEDS = range(334401001, 334401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
