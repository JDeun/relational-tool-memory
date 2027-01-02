"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_dawnlakeswift as base

SEEDS = range(226001001, 226001005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
