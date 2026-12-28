"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_creamstork as base

SEEDS = range(102801001, 102801004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
