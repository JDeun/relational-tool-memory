"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_berryjay as base

SEEDS = range(65501001, 65501009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
