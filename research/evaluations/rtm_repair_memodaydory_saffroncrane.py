"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_sugarstork as base

SEEDS = range(122801001, 122801004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
