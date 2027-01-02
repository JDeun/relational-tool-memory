"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_amberswift as base

SEEDS = range(83201001, 83201017)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
