"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_tanninlark as base

SEEDS = range(74401001, 74401017)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
