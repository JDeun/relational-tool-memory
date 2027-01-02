"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_beechmartin as base

SEEDS = range(71201001, 71201004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
