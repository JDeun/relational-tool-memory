"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_aspenpinesnipe as base

SEEDS = range(269201001, 269201007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
