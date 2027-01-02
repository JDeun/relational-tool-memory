"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_violetbayfinch as base

SEEDS = range(145801001, 145801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
