"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_bluegoshawk as base

SEEDS = range(60901001, 60901003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
