"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_mornstonefinch as base

SEEDS = range(317401001, 317401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
