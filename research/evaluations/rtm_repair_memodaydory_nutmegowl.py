"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_violetauk as base

SEEDS = range(128201001, 128201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
