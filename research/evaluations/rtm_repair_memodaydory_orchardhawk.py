"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_wheatgull as base

SEEDS = range(58901001, 58901002)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
