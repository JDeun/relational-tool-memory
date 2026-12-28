"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_rainparrot as base

SEEDS = range(123801001, 123801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
