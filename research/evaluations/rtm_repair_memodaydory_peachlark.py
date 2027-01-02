"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_paleharrier as base

SEEDS = range(86801001, 86801004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
