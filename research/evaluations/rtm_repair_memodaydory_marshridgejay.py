"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_sablebrookfinch as base

SEEDS = range(146601001, 146601005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
