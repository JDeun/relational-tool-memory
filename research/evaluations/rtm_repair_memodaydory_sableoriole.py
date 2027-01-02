"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_wheatrobin as base

SEEDS = range(137801001, 137801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
