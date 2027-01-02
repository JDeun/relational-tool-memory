"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_brownowl as base

SEEDS = range(50901001, 50901065)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
