"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_forestbankauk as base

SEEDS = range(306401001, 306401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
