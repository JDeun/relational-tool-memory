"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_silverfrancolin as base

SEEDS = range(103401001, 103401005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
