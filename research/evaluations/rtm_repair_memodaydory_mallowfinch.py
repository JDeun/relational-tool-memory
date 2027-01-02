"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_copperprion as base

SEEDS = range(77001001, 77001004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
