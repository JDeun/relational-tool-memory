"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_jadeprion as base

SEEDS = range(82201001, 82201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
