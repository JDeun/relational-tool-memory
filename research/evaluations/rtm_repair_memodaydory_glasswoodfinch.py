"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_daisyshoaltern as base

SEEDS = range(346401001, 346401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
