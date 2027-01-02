"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_ambercloudlark as base

SEEDS = range(156701001, 156701005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
