"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_quartzmartin as base

SEEDS = range(64901001, 64901003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
