"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_paleheron as base

SEEDS = range(54901001, 54901033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
