"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_nacreowl as base

SEEDS = range(79801001, 79801007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
