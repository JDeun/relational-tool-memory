"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_tealstork as base

SEEDS = range(125801001, 125801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
