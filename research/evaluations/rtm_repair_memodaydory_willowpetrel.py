"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_limejay as base

SEEDS = range(71401001, 71401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
