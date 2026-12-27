"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_forestplover as base

SEEDS = range(48201001, 48201004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
