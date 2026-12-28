"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_redwingowl as base

SEEDS = range(51101001, 51101033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
