"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_cottonibis as base

SEEDS = range(108201001, 108201004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
