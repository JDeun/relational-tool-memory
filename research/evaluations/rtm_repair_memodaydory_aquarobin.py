"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_tawnyheron as base

SEEDS = range(83401001, 83401013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
