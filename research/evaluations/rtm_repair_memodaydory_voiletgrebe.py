"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_greyswallow as base

SEEDS = range(51701001, 51701033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
