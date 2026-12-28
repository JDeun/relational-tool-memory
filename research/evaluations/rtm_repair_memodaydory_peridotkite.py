"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_fawnfinch as base

SEEDS = range(66301001, 66301003)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
