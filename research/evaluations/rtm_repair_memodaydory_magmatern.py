"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_pearlskua as base

SEEDS = range(79401001, 79401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
