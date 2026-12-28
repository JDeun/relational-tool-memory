"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_teakgrebe as base

SEEDS = range(103601001, 103601007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
