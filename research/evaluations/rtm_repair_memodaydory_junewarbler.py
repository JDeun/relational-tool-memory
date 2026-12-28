"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_rippleswift as base

SEEDS = range(55101001, 55101003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
