"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_dunejacana as base

SEEDS = range(144801001, 144801004)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
