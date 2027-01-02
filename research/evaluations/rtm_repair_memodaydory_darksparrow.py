"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_sunmartin as base

SEEDS = range(48401001, 48401004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
