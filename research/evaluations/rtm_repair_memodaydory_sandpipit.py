"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_marblekiwi as base

SEEDS = range(102001001, 102001007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
