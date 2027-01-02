"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_heathridgefinch as base

SEEDS = range(464201001, 464201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
