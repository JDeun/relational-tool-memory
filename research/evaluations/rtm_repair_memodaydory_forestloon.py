"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_orangelark as base

SEEDS = range(105001001, 105001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
