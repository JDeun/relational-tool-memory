"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_copperplover as base

SEEDS = range(126801001, 126801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
