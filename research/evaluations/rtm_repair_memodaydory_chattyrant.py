"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_titspinetail as base

SEEDS = range(36801001, 36801013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
