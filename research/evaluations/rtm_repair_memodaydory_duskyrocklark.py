"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_birchdaleswift as base

SEEDS = range(265201001, 265201013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
