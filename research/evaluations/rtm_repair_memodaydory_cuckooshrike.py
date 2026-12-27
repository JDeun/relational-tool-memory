"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_nighthawk as base

SEEDS = range(33001001, 33001009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
