"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_orchardgreyauk as base

SEEDS = range(222001001, 222001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
