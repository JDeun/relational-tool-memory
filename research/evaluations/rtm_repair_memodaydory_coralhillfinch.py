"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_snowbankrobin as base

SEEDS = range(198401001, 198401005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
