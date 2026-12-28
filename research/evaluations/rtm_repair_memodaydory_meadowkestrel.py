"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_lapwingjay as base

SEEDS = range(72201001, 72201003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
