"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_birchbaydove as base

SEEDS = range(358401001, 358401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
