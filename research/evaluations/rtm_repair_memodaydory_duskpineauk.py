"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_orchardbanksnipe as base

SEEDS = range(261201001, 261201013)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
