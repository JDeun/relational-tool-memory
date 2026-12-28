"""Independent replication on a new range of wirings."""

import json

import rtm_repair_memodaydory_fernfalcon as base

SEEDS = range(55701001, 55701017)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
