"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_ambleseaauk as base

SEEDS = range(462201001, 462201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
