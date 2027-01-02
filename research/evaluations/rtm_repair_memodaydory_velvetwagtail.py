"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_riverwarbler as base

SEEDS = range(54301001, 54301003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
