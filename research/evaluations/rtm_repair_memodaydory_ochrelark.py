"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_fieldskua as base

SEEDS = range(73601001, 73601007)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
