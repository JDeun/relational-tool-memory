"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_nightbuntingfinch as base

SEEDS = range(123401001, 123401005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
