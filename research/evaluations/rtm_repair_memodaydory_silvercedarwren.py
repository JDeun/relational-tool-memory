"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_glenwillowlark as base

SEEDS = range(270801001, 270801009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
