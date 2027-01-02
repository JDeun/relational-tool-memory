"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_saltprion as base

SEEDS = range(85601001, 85601007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
