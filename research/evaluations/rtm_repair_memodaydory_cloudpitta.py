"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_sandswallow as base

SEEDS = range(99001001, 99001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
