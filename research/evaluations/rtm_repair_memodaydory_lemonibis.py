"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_whitesiskin as base

SEEDS = range(113001001, 113001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
