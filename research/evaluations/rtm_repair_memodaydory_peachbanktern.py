"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_brightgrovechat as base

SEEDS = range(268401001, 268401007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
