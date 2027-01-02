"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_strawquail as base

SEEDS = range(105401001, 105401005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
