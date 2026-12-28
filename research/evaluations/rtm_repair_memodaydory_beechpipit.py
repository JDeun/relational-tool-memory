"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_copperprinia as base

SEEDS = range(86401001, 86401033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
