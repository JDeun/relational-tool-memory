"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_pepperhawk as base

SEEDS = range(85401001, 85401009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
