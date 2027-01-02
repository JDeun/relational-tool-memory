"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_pineknot as base

SEEDS = range(126401001, 126401005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
