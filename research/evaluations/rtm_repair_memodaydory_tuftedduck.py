"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_ruddyduck as base

SEEDS = range(36401001, 36401013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
