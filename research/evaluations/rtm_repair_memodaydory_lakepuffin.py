"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_ashyowl as base

SEEDS = range(51901001, 51901033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
