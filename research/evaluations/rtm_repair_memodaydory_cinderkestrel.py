"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_shadowchat as base

SEEDS = range(89201001, 89201013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
