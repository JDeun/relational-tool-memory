"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_driftmeadowchat as base

SEEDS = range(282601001, 282601009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
