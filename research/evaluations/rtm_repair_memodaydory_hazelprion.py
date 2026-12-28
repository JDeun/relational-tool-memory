"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_mottledrail as base

SEEDS = range(86001001, 86001017)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
