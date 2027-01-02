"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_autumnlakekite as base

SEEDS = range(186001001, 186001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
