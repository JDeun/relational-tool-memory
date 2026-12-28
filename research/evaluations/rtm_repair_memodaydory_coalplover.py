"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_paleibis as base

SEEDS = range(135401001, 135401004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
