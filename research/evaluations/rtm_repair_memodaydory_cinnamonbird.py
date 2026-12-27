"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_ribbonbird as base

SEEDS = range(47801001, 47801003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
