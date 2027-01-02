"""New wirings and observations for the independent range."""

import json

import rtm_repair_memodaydory_riverfirtern as base

SEEDS = range(316201001, 316201009)
if __name__ == "__main__":
    print(json.dumps(base.study(SEEDS), sort_keys=True, allow_nan=False))
