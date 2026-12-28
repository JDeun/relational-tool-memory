"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_butterowl as base

SEEDS = range(72401001, 72401007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
