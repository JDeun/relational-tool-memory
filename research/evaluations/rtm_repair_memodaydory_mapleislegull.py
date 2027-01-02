"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_tidebirchowl as base

SEEDS = range(364201001, 364201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
