"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_cragowl as base

SEEDS = range(87601001, 87601041)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
