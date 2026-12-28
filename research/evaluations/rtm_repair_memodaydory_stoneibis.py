"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_seagreyowl as base

SEEDS = range(109801001, 109801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
