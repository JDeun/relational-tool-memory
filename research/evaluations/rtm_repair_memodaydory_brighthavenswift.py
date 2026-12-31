"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_oliveportauk as base

SEEDS = range(325001001, 325001009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
