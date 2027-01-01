"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_lakebirchwren as base

SEEDS = range(446401001, 446401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
