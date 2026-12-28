"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_crestlark as base

SEEDS = range(84801001, 84801025)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
