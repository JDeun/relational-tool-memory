"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_mistlark as base

SEEDS = range(82001001, 82001007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
