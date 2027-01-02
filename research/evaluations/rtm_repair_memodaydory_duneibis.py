"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_lapisrobin as base

SEEDS = range(127001001, 127001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
