"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_seaglassjay as base

SEEDS = range(87201001, 87201041)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
