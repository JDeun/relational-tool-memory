"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_sprucebaymartin as base

SEEDS = range(382401001, 382401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
