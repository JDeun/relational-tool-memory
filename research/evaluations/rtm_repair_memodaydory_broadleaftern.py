"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_orchardridgeauk as base

SEEDS = range(238001001, 238001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
