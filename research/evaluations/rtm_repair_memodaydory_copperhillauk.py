"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_sandbankdove as base

SEEDS = range(297001001, 297001009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
