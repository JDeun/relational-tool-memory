"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_mulberrylark as base

SEEDS = range(92001001, 92001013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
