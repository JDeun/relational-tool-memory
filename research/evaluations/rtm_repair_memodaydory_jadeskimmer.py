"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_verdintit as base

SEEDS = range(92801001, 92801041)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
