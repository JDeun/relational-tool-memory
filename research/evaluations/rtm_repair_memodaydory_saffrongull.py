"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_silverwaxbill as base

SEEDS = range(129201001, 129201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
