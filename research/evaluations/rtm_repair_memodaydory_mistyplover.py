"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_lilacpewee as base

SEEDS = range(112801001, 112801009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
