"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_tideozel as base

SEEDS = range(87401001, 87401041)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
