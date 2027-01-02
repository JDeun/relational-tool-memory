"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_sprucelark as base

SEEDS = range(57701001, 57701013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
