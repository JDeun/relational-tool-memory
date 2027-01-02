"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_mountainlark as base

SEEDS = range(55501001, 55501033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
