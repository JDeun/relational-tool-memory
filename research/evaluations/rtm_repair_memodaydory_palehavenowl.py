"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_heathwoodswift as base

SEEDS = range(167201001, 167201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
