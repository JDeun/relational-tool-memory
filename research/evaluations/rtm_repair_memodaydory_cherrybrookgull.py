"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_goldenbaytern as base

SEEDS = range(236201001, 236201005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
