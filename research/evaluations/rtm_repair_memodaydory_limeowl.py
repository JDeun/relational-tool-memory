"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_meadowpewee as base

SEEDS = range(122601001, 122601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
