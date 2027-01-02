"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_oakstreamtern as base

SEEDS = range(192001001, 192001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
