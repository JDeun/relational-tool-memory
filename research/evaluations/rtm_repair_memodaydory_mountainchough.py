"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_obsidiancrow as base

SEEDS = range(76401001, 76401003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
