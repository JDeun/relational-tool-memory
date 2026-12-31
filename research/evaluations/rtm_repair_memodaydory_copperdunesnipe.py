"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_clearhazelgull as base

SEEDS = range(344801001, 344801009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
