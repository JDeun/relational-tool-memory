"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_darkfinch as base

SEEDS = range(43801001, 43801003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
