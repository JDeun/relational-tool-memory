"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_meadowprion as base

SEEDS = range(73401001, 73401011)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
