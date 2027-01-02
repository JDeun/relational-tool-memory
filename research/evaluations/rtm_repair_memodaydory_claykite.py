"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_nutmegprion as base

SEEDS = range(71001001, 71001004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
