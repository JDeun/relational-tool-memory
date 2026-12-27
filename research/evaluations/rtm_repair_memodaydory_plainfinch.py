"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_goldenpipit as base

SEEDS = range(47601001, 47601004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
