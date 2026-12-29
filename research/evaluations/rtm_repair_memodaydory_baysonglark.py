"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_driftwoodwren as base

SEEDS = range(153301001, 153301005)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
