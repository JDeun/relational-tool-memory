"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_sandtern as base

SEEDS = range(85801001, 85801025)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
