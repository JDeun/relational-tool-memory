"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_lilacbirchfinch as base

SEEDS = range(320801001, 320801009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
