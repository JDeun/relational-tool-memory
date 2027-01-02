"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_willowsiskin as base

SEEDS = range(98601001, 98601009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
