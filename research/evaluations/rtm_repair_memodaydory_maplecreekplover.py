"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_pinefrostkite as base

SEEDS = range(460601001, 460601009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
