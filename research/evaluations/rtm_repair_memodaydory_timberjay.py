"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_swiftprion as base

SEEDS = range(74201001, 74201003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
