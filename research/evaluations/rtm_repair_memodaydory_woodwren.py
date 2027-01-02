"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_velvetgull as base

SEEDS = range(59901001, 59901003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
