"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_fallmartin as base

SEEDS = range(52501001, 52501003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
