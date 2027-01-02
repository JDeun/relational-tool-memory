"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_marshowl as base

SEEDS = range(44401001, 44401004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
