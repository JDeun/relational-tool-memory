"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_tundramyna as base

SEEDS = range(146401001, 146401004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
