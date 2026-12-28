"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_pinetailor as base

SEEDS = range(133201001, 133201004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
