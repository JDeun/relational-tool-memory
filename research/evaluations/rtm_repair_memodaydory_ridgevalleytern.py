"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_goldsandpipit as base

SEEDS = range(318201001, 318201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
