"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_cloudgull as base

SEEDS = range(86601001, 86601041)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
