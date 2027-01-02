"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_beryltern as base

SEEDS = range(79201001, 79201006)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
