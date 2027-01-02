"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_wildmeadowauk as base

SEEDS = range(370201001, 370201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
