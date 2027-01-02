"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_whitesander as base

SEEDS = range(54501001, 54501003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
