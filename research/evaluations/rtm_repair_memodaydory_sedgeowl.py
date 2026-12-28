"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_honeyrail as base

SEEDS = range(67801001, 67801009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
