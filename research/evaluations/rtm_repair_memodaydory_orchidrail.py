"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_ochresnipe as base

SEEDS = range(129601001, 129601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
