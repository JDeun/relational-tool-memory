"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_frostwarbler as base

SEEDS = range(88201001, 88201007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
