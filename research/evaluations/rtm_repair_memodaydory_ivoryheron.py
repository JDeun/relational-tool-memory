"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_azurewarbler as base

SEEDS = range(97401001, 97401004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
