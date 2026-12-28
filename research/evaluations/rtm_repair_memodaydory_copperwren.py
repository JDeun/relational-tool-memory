"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_snowypewee as base

SEEDS = range(91801001, 91801033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
