"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_bateleur as base

SEEDS = range(37601001, 37601013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
