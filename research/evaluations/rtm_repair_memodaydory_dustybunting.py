"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_alderlark as base

SEEDS = range(108801001, 108801007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
