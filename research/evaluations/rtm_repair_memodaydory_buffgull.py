"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_baymerlin as base

SEEDS = range(117401001, 117401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
