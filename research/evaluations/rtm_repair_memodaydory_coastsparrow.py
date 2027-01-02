"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_rednecklark as base

SEEDS = range(53301001, 53301033)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
