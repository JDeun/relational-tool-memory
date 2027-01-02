"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_northbaywren as base

SEEDS = range(174801001, 174801005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
