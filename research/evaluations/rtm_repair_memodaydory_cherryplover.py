"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_violetgull as base

SEEDS = range(95801001, 95801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
