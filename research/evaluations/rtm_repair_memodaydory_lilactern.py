"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_petrelstar as base

SEEDS = range(50601001, 50601129)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
