"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_longbill as base

SEEDS = range(37801001, 37801013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
