"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_cedarwhimbrel as base

SEEDS = range(141601001, 141601004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
