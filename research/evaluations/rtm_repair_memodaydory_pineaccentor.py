"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_jasperauk as base

SEEDS = range(130601001, 130601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
