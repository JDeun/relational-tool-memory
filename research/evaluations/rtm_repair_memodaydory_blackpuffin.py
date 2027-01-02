"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_tawnyeagle as base

SEEDS = range(47401001, 47401004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
