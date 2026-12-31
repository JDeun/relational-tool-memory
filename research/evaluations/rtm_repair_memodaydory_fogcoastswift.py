"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_sandpineauk as base

SEEDS = range(268601001, 268601007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
